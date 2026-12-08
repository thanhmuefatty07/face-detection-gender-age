"""
Sharded FP16 Biometric Checkpoint Engine & LLRD Parameter Grouping
==================================================================
Provides HuggingFace-style automatic sharded checkpoint persistence so high-capacity
models like CHRONOS-HybridNet V1-Base (~98.5M params, ~197 MB FP16) split cleanly into
< 100 MiB shards (`part_00.pt`, `part_01.pt`, ... + `manifest.json` with SHA-256 hashes)
while remaining 100% compatible with legacy single-file `.pt` checkpoints.

Also provides Layer-wise Learning Rate Decay (LLRD) parameter grouping with automatic
weight-decay exclusion on 1D norms, biases, GRN, LayerScale, and positional embeddings.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


DEFAULT_MAX_SHARD_BYTES: int = 95 * 1024 * 1024  # 95 MiB (< 100 MiB GitHub hard limit)
SHARD_MANIFEST_FILENAME: str = "manifest.json"
_SAFE_SHARD_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _atomic_torch_save(obj: Any, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _should_keep_fp32(key: str, tensor: torch.Tensor) -> bool:
    """
    Keeps small 0D/1D norms, gates, LayerScale, GRN, stem filters, and fixed buffers
    in float32 for zero FP16 precision loss at negligible (<0.3 MB) storage cost.
    """
    if not tensor.is_floating_point():
        return True
    if tensor.ndim <= 1 or tensor.numel() <= 4096:
        return True
    low = key.lower()
    if any(
        tok in low
        for tok in (
            "photometric_stem",
            "high_freq_branch.hf_kernels",
            "high_freq_branch.luma_weights",
            "high_freq_branch.hf_gate",
            "provenance_adapter",
            "fine_interval_partition",
            "age_bins_vec",
            "hier_interval_scale",
            "sym_gate",
            "pos_embed",
            "gamma",
            "beta",
        )
    ):
        return True
    return False


def _prepare_tensor_for_storage(key: str, tensor: torch.Tensor, dtype: Optional[torch.dtype]) -> torch.Tensor:
    t = tensor.detach().cpu().contiguous()
    if dtype is not None and t.is_floating_point() and not _should_keep_fp32(key, t):
        t = t.to(dtype=dtype)
    return t


def save_sharded_checkpoint(
    state_dict: Dict[str, torch.Tensor],
    output_dir: str | Path,
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    dtype: Optional[torch.dtype] = torch.float16,
    metadata: Optional[Dict[str, Any]] = None,
    model_config: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Saves a PyTorch state_dict into deterministic, size-bounded shard files
    (`part_00.pt`, `part_01.pt`, ...) plus an atomic `manifest.json` with SHA-256 digests.

    Every shard is guaranteed to stay below `max_shard_bytes` (default 95 MiB) unless a
    single individual tensor exceeds `max_shard_bytes` on its own.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if max_shard_bytes < 64 * 1024:
        raise ValueError(f"max_shard_bytes must be >= 65536, got {max_shard_bytes}")

    # Account for torch zip/pickle container overhead (~512 KiB safety margin for normal shards)
    overhead_reserve = min(512 * 1024, max(4096, max_shard_bytes // 32))
    effective_budget = max(4096, int(max_shard_bytes) - overhead_reserve)

    shards_data: List[Dict[str, torch.Tensor]] = []
    current_shard: Dict[str, torch.Tensor] = {}
    current_bytes = 0
    total_params = 0

    for k in sorted(state_dict.keys()):
        raw_v = state_dict[k]
        if not torch.is_tensor(raw_v):
            continue
        t = _prepare_tensor_for_storage(k, raw_v, dtype=dtype)
        t_bytes = int(t.numel() * t.element_size()) + len(k.encode("utf-8")) + 256
        total_params += int(t.numel())

        if current_shard and (current_bytes + t_bytes > effective_budget):
            shards_data.append(current_shard)
            current_shard = {}
            current_bytes = 0

        current_shard[k] = t
        current_bytes += t_bytes

    if current_shard or not shards_data:
        shards_data.append(current_shard)

    # Remove any stale part_*.pt files from an earlier larger shard count
    new_shard_names = {f"part_{idx:02d}.pt" for idx in range(len(shards_data))}
    for stale in out_dir.glob("part_*.pt"):
        if stale.name not in new_shard_names:
            try:
                stale.unlink()
            except Exception:
                pass

    shard_entries: List[Dict[str, Any]] = []
    total_bytes = 0
    for idx, shard_dict in enumerate(shards_data):
        fname = f"part_{idx:02d}.pt"
        shard_path = out_dir / fname
        _atomic_torch_save(shard_dict, shard_path)
        sz = int(shard_path.stat().st_size)
        digest = _sha256_file(shard_path)
        total_bytes += sz
        shard_entries.append({
            "filename": fname,
            "size_bytes": sz,
            "sha256": digest,
            "num_tensors": len(shard_dict),
            "keys": sorted(shard_dict.keys()),
        })

    inferred_cfg = infer_model_config_from_state_dict(state_dict)
    meta_dict = dict(metadata or {})
    explicit_cfg: Dict[str, Any] = {}
    if isinstance(meta_dict.get("model_config"), dict):
        explicit_cfg.update(meta_dict["model_config"])
    if isinstance(model_config, dict):
        explicit_cfg.update(model_config)
    for k_meta in ("backbone_name", "timm_backbone_name", "arch_variant", "reparameterized"):
        if k_meta in meta_dict and meta_dict[k_meta] is not None and k_meta not in explicit_cfg:
            explicit_cfg[k_meta] = meta_dict[k_meta]
    merged_cfg = dict(inferred_cfg)
    for k_ex, v_ex in explicit_cfg.items():
        if v_ex is not None:
            merged_cfg[k_ex] = v_ex

    manifest: Dict[str, Any] = {
        "format_version": "chronos-sharded-v1",
        "storage_dtype": str(dtype).replace("torch.", "") if dtype is not None else "native",
        "max_shard_bytes": int(max_shard_bytes),
        "total_bytes": int(total_bytes),
        "total_params": int(total_params),
        "num_shards": len(shard_entries),
        "model_config": merged_cfg,
        "shards": shard_entries,
        "metadata": meta_dict,
    }

    manifest_path = out_dir / SHARD_MANIFEST_FILENAME
    _atomic_write_bytes(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest_path


def load_sharded_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    verify_sha256: bool = True,
    cast_dtype: Optional[torch.dtype] = torch.float32,
    expected_sha256: Optional[str] = None,
    allow_unsafe_pickle: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Loads either a sharded checkpoint (directory or `manifest.json`) or a legacy single `.pt` file.
    Validates shard filenames against path traversal/symlinks, enforces `weights_only=True` by
    default (SEC-3 anti-pickle RCE), and verifies SHA-256 checksums before loading.
    Returns `(state_dict, manifest_or_metadata)`.
    """
    p = Path(path)
    if p.is_dir():
        manifest_path = p / SHARD_MANIFEST_FILENAME
    elif p.is_file() and p.name == SHARD_MANIFEST_FILENAME:
        manifest_path = p
    elif p.is_file():
        if verify_sha256:
            exp_single = str(expected_sha256).strip().lower() if expected_sha256 else None
            if exp_single is None:
                sc_p = p.with_name(p.name + ".sha256")
                if sc_p.is_file():
                    parts = sc_p.read_text(encoding="utf-8", errors="replace").strip().split()
                    if parts:
                        exp_single = parts[0].strip().lower()
            if exp_single is not None:
                act_single = _sha256_file(p).lower()
                if act_single != exp_single:
                    raise ValueError(
                        f"SHA-256 mismatch on checkpoint {p.name}: expected {exp_single}, got {act_single}"
                    )
        ckpt = torch.load(p, map_location=map_location, weights_only=(not allow_unsafe_pickle))
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            sd = ckpt["model_state_dict"]
            meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
        elif isinstance(ckpt, dict) and "state_dict" in ckpt and not any(torch.is_tensor(v) for v in ckpt.values()):
            sd = ckpt["state_dict"]
            meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        else:
            sd = ckpt
            meta = {}
        if cast_dtype is not None:
            sd = {
                k: (v.to(dtype=cast_dtype) if torch.is_tensor(v) and v.is_floating_point() and v.dtype != cast_dtype else v)
                for k, v in sd.items()
            }
        meta = dict(meta)
        meta.setdefault("model_config", infer_model_config_from_state_dict(sd))
        return sd, meta
    else:
        raise FileNotFoundError(f"Checkpoint path not found: {p}")

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Sharded checkpoint manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"Invalid sharded manifest (missing shards list): {manifest_path}")

    base_dir = manifest_path.parent.resolve()
    merged: Dict[str, torch.Tensor] = {}

    for entry in shards:
        fname = str(entry.get("filename", "")).strip()
        if not fname or "/" in fname or "\\" in fname or fname in {".", ".."} or not _SAFE_SHARD_NAME_RE.match(fname):
            raise ValueError(f"Unsafe shard filename in manifest: {fname!r}")
        raw_shard = base_dir / fname
        if raw_shard.is_symlink():
            raise ValueError(f"Symlink shard rejected in manifest: {fname!r}")
        shard_path = raw_shard.resolve()
        try:
            shard_path.relative_to(base_dir)
        except ValueError as exc:
            raise ValueError(f"Shard path escapes checkpoint directory: {fname!r}") from exc
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint shard: {shard_path}")

        if verify_sha256:
            expected_hash = str(entry.get("sha256", "")).strip().lower()
            actual_hash = _sha256_file(shard_path).lower()
            if not expected_hash or actual_hash != expected_hash:
                raise ValueError(
                    f"SHA-256 mismatch on shard {fname}: expected {expected_hash}, got {actual_hash}"
                )

        part_sd = torch.load(shard_path, map_location=map_location, weights_only=True)
        if not isinstance(part_sd, dict):
            raise ValueError(f"Shard {fname} did not contain a state_dict mapping")
        for k, v in part_sd.items():
            if k in merged:
                raise ValueError(f"Duplicate state_dict key {k!r} across checkpoint shards")
            if cast_dtype is not None and torch.is_tensor(v) and v.is_floating_point() and v.dtype != cast_dtype:
                v = v.to(dtype=cast_dtype)
            merged[k] = v

    return merged, manifest


def infer_model_config_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    """
    Infers BiometricMultiTaskModel constructor arguments directly from tensor keys and shapes
    so any legacy v0, CHRONOS V1-Tiny, or CHRONOS V1-Base checkpoint loads with strict=True.
    """
    keys = set(state_dict.keys())
    has_cross_attn = any(k.startswith("fusion.cross_attn_blocks.") for k in keys)

    # Count cross-attention blocks
    cross_indices = set()
    for k in keys:
        if k.startswith("fusion.cross_attn_blocks."):
            parts = k.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                cross_indices.add(int(parts[2]))
    num_cross_layers = len(cross_indices) if cross_indices else 0

    # Infer Re-ID dimension and num_age_bins
    reid_w = state_dict.get("reid_head.0.weight")
    reid_dim = int(reid_w.shape[0]) if torch.is_tensor(reid_w) and reid_w.ndim == 2 else 64
    age_w = state_dict.get("age_ldl_head.3.weight")
    num_age_bins = int(age_w.shape[0]) if torch.is_tensor(age_w) and age_w.ndim == 2 else 101

    # Infer fusion channel dimensions
    proj2_w = state_dict.get("fusion.proj2.weight")
    proj3_w = state_dict.get("fusion.proj3.weight")
    proj4_w = state_dict.get("fusion.proj4.weight")
    c2 = int(proj2_w.shape[1]) if torch.is_tensor(proj2_w) and proj2_w.ndim >= 2 else 192
    c3 = int(proj3_w.shape[1]) if torch.is_tensor(proj3_w) and proj3_w.ndim >= 2 else 384
    c4 = int(proj4_w.shape[1]) if torch.is_tensor(proj4_w) and proj4_w.ndim >= 2 else 768
    proj_dim = int(proj2_w.shape[0]) if torch.is_tensor(proj2_w) and proj2_w.ndim >= 2 else 128

    fusion_w = state_dict.get("fusion.fusion.0.weight")
    fused_dim = int(fusion_w.shape[0]) if torch.is_tensor(fusion_w) and fusion_w.ndim == 2 else 512

    cross_pos = state_dict.get("fusion.cross_pos_embed")
    cross_dim = int(cross_pos.shape[-1]) if torch.is_tensor(cross_pos) and cross_pos.ndim == 3 else 256

    cross_fc1 = state_dict.get("fusion.cross_attn_blocks.0.fc1.weight")
    mlp_ratio = float(cross_fc1.shape[0]) / float(max(1, cross_dim)) if torch.is_tensor(cross_fc1) and cross_fc1.ndim == 2 else 2.0

    # Infer backbone family from Stage 2/3/4 widths
    has_high_freq_branch = any(k.startswith("high_freq_branch.") for k in keys)
    has_provenance_head = any(k.startswith("provenance_adapter.") for k in keys)
    align_imagenet_norm = "photometric_stem.imagenet_mean" in keys
    hf_w = state_dict.get("high_freq_branch.proj.0.weight")
    hf_dim = int(hf_w.shape[0]) if torch.is_tensor(hf_w) and hf_w.ndim == 2 else (128 if has_high_freq_branch else 0)

    has_repvit_keys = any(".token_mixer." in k or ".channel_mixer." in k for k in keys)
    has_starnet_keys = any(".dwconv.conv." in k for k in keys) and any(".f1." in k for k in keys)
    is_reparameterized = bool(
        has_repvit_keys
        and (
            any(".token_mixer.reparam." in k or ".reparam_conv." in k for k in keys)
            or (
                any(k.endswith(".token_mixer.weight") for k in keys)
                and not any(".token_mixer.conv." in k for k in keys)
            )
        )
    )

    if has_repvit_keys:
        backbone_name = "repvit_m1_5.dist_450e_in1k"
    elif has_starnet_keys:
        backbone_name = "starnet_s4"
    elif (c2, c3, c4) == (256, 512, 1024):
        backbone_name = "convnextv2_base"
    elif (c2, c3, c4) == (384, 768, 1536):
        backbone_name = "convnextv2_large"
    elif (c2, c3, c4) == (160, 320, 640):
        backbone_name = "convnextv2_nano"
    elif (c2, c3, c4) == (128, 256, 512):
        backbone_name = "convnextv2_pico"
    else:
        backbone_name = "convnextv2_tiny"

    if has_cross_attn:
        if has_high_freq_branch or has_provenance_head or align_imagenet_norm:
            arch_variant = "chronos_v2_base"
        elif backbone_name == "convnextv2_base" or num_cross_layers >= 3 or fused_dim >= 768:
            arch_variant = "chronos_v1_base"
        else:
            arch_variant = "chronos_v1"
    elif has_high_freq_branch or has_provenance_head or align_imagenet_norm:
        arch_variant = "chronos_edge_cnn"
    else:
        arch_variant = "legacy_v0"

    use_photometric_stem = (
        "photometric_stem.dw_conv.weight" in keys
        or any(k.startswith("photometric_stem.pw_") for k in keys)
    )

    cfg: Dict[str, Any] = {
        "backbone_name": backbone_name,
        "arch_variant": arch_variant,
        "num_age_bins": num_age_bins,
        "reid_dim": reid_dim,
        "proj_dim": proj_dim,
        "fused_dim": fused_dim,
        "cross_dim": cross_dim,
        "num_cross_layers": num_cross_layers,
        "mlp_ratio": mlp_ratio,
        "use_photometric_stem": use_photometric_stem,
    }
    if has_high_freq_branch or has_provenance_head or align_imagenet_norm:
        cfg["use_high_freq_branch"] = has_high_freq_branch
        cfg["hf_dim"] = hf_dim
        cfg["use_provenance_head"] = has_provenance_head
        cfg["align_imagenet_norm"] = align_imagenet_norm
    if is_reparameterized:
        cfg["reparameterized"] = True
    return cfg


def resolve_default_biometric_checkpoint(
    models_dir: str | Path,
    prefer_backbone: Optional[str] = None,
) -> Tuple[Optional[Path], Dict[str, Any]]:
    """
    Resolves the best available biometric checkpoint in `models_dir`:
    - If `prefer_backbone` explicitly asks for `convnextv2_tiny`, returns the legacy `.pt` if present.
    - Otherwise prefers `chronos_hybridnet_v1_base/manifest.json` (sharded ~98.5M FP16),
      then `chronos_hybridnet_v1_base.pt`, then `convnextv2_tiny_biometrics.pt`.
    """
    m_dir = Path(models_dir)
    req = str(prefer_backbone or "").strip().lower()

    if req in ("convnextv2_tiny", "legacy", "legacy_v0"):
        tiny_pt = m_dir / "convnextv2_tiny_biometrics.pt"
        if tiny_pt.is_file():
            return tiny_pt, {"backbone_name": "convnextv2_tiny", "arch_variant": "legacy_v0", "sharded": False}
        return None, {}

    if req in ("chronos_edge_cnn", "edge_cnn", "chronos_v2_edge"):
        for cand_edge in ("chronos_edge_cnn_v2", "chronos_edge_cnn"):
            em = m_dir / cand_edge / SHARD_MANIFEST_FILENAME
            if em.is_file():
                try:
                    meta = json.loads(em.read_text(encoding="utf-8"))
                    cfg = dict(meta.get("model_config", {}))
                    cfg["sharded"] = True
                    return em.parent, cfg
                except Exception:
                    pass
        return None, {}

    for cand_sh in ("chronos_hybridnet_v2_base", "chronos_hybridnet_v1_base"):
        if req in ("chronos_v1_base", "v1_base") and cand_sh == "chronos_hybridnet_v2_base":
            continue
        sharded_manifest = m_dir / cand_sh / SHARD_MANIFEST_FILENAME
        if sharded_manifest.is_file():
            try:
                meta = json.loads(sharded_manifest.read_text(encoding="utf-8"))
                cfg = dict(meta.get("model_config", {}))
                cfg["sharded"] = True
                return sharded_manifest.parent, cfg
            except Exception:
                pass

    base_pt = m_dir / "chronos_hybridnet_v1_base.pt"
    if base_pt.is_file():
        return base_pt, {"backbone_name": "convnextv2_base", "arch_variant": "chronos_v1_base", "sharded": False}

    if req in ("", "auto", "convnextv2_tiny"):
        tiny_pt = m_dir / "convnextv2_tiny_biometrics.pt"
        if tiny_pt.is_file():
            return tiny_pt, {"backbone_name": "convnextv2_tiny", "arch_variant": "legacy_v0", "sharded": False}

    return None, {}


def build_model_from_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    verify_sha256: bool = True,
    strict: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Instantiates the exact matching BiometricMultiTaskModel variant from a sharded or
    single-file checkpoint and loads weights cleanly.
    """
    from .backbone import BiometricMultiTaskModel

    state_dict, meta = load_sharded_checkpoint(
        path, map_location=map_location, verify_sha256=verify_sha256, cast_dtype=torch.float32
    )
    cfg = dict(meta.get("model_config") or infer_model_config_from_state_dict(state_dict))
    meta_sub = meta.get("metadata") if isinstance(meta, dict) and isinstance(meta.get("metadata"), dict) else {}
    bb_to_build = str(cfg.get("timm_backbone_name") or cfg.get("backbone_name") or "convnextv2_tiny")
    is_reparam = bool(cfg.get("reparameterized", False) or meta_sub.get("reparameterized", False))
    model = BiometricMultiTaskModel(
        backbone_name=bb_to_build,
        num_age_bins=int(cfg.get("num_age_bins", 101)),
        reid_dim=int(cfg.get("reid_dim", 64)),
        pretrained=False,
        drop_path_rate=0.0,
        use_photometric_stem=bool(cfg.get("use_photometric_stem", True)),
        arch_variant=str(cfg.get("arch_variant", "legacy_v0")),
        proj_dim=cfg.get("proj_dim"),
        fused_dim=cfg.get("fused_dim"),
        cross_dim=cfg.get("cross_dim"),
        num_cross_layers=cfg.get("num_cross_layers") or None,
        mlp_ratio=cfg.get("mlp_ratio"),
        use_high_freq_branch=cfg.get("use_high_freq_branch"),
        hf_dim=cfg.get("hf_dim"),
        use_provenance_head=cfg.get("use_provenance_head"),
        align_imagenet_norm=cfg.get("align_imagenet_norm"),
    )
    if is_reparam and hasattr(model, "reparameterize"):
        model.reparameterize()
    try:
        model.load_state_dict(state_dict, strict=strict)
    except RuntimeError:
        # Handle RepViT / FastViT reparameterized checkpoints saved without the explicit flag
        if not is_reparam and hasattr(model, "reparameterize") and any(
            tok in bb_to_build.lower() for tok in ("repvit", "fastvit", "mobileone")
        ):
            try:
                model.reparameterize()
                model.load_state_dict(state_dict, strict=strict)
            except RuntimeError:
                if strict:
                    raise
                model.load_state_dict(state_dict, strict=False)
        else:
            if strict:
                raise
            model.load_state_dict(state_dict, strict=False)

    # Restore optional post-hoc temperature calibration from sharded manifest metadata
    cal_block = None
    if isinstance(meta, dict):
        if isinstance(meta.get("metadata"), dict) and isinstance(meta["metadata"].get("calibration"), dict):
            cal_block = meta["metadata"]["calibration"]
        elif isinstance(meta.get("calibration"), dict):
            cal_block = meta["calibration"]
    if isinstance(cal_block, dict):
        try:
            t_age = float(cal_block.get("age_temperature", 1.0))
            if math.isfinite(t_age) and 0.1 <= t_age <= 10.0:
                model.age_temperature = t_age
        except (TypeError, ValueError):
            pass
        try:
            t_gen = float(cal_block.get("gender_temperature", 1.0))
            if math.isfinite(t_gen) and 0.1 <= t_gen <= 10.0:
                model.gender_temperature = t_gen
        except (TypeError, ValueError):
            pass
        try:
            b_gen = float(cal_block.get("gender_bias", 0.0))
            if math.isfinite(b_gen) and -5.0 <= b_gen <= 5.0:
                model.gender_bias = b_gen
        except (TypeError, ValueError):
            pass

    return model, meta


def _collect_backbone_stage_block_counts(model: nn.Module) -> Dict[int, int]:
    """
    Inspects actual per-stage block counts (`max_block_idx + 1`) across `backbone.*`
    parameters so LLRD scales smoothly across shallow Edge CNNs (`convnextv2_pico`:
    `[2, 2, 6, 2]`), mid-depth CNNs (`repvit_m1_5`: `[4, 4, 24, 4]`), and deep
    Flagship backbones (`convnextv2_base`: `[3, 3, 27, 3]`).
    Non-staged backbones (`layers.N` / `blocks.N`) are recorded under key `-1`.
    """
    max_block_by_stage: Dict[int, int] = {}
    for name, _ in model.named_parameters():
        if not name.startswith("backbone."):
            continue
        m_stage = re.search(r"stages[_.](\d+)", name)
        if m_stage is not None:
            s_idx = int(m_stage.group(1))
            m_block = re.search(r"blocks[_.](\d+)", name)
            b_idx = int(m_block.group(1)) if m_block is not None else 0
            if s_idx not in max_block_by_stage or b_idx > max_block_by_stage[s_idx]:
                max_block_by_stage[s_idx] = b_idx
        else:
            m_layer = re.search(r"(?:layers|blocks)[_.](\d+)", name)
            if m_layer is not None:
                l_idx = int(m_layer.group(1))
                if -1 not in max_block_by_stage or l_idx > max_block_by_stage[-1]:
                    max_block_by_stage[-1] = l_idx
    return {s_idx: max_b + 1 for s_idx, max_b in max_block_by_stage.items()}


def _infer_layer_depth_id(
    param_name: str,
    max_backbone_layer: int = 12,
    stage_block_counts: Optional[Dict[int, int]] = None,
) -> int:
    """
    Maps parameter names in BiometricMultiTaskModel / ConvNeXt-V2 / RepViT to an ordinal
    depth ID in [0 .. max_backbone_layer + 2]:
      0: backbone stem / patch_embed
      1..max_backbone_layer: photometric_stem & backbone stages 0..3 (block-count-aware!)
      max_backbone_layer + 1: multi-scale fusion, high-frequency branch & global attention
      max_backbone_layer + 2: prediction heads & orthogonal projection
    """
    if param_name.startswith("photometric_stem."):
        return 1
    if param_name.startswith("backbone."):
        if "stem" in param_name or "patch_embed" in param_name:
            return 0
        # timm ConvNeXt-V2 / RepViT features_only names: backbone.stages_0.blocks.0..., backbone.stages_2.blocks.N...
        m_stage = re.search(r"stages[_.](\d+)", param_name)
        m_block = re.search(r"blocks[_.](\d+)", param_name)
        if m_stage is not None:
            stage_idx = int(m_stage.group(1))
            if stage_idx == 0:
                return 1
            if stage_idx == 1:
                return 2
            if stage_idx == 2:
                s2_min = min(3, max(1, max_backbone_layer - 1))
                s2_max = max(s2_min, max_backbone_layer - 1)
                # Downsample transition precedes stage-2 block 0
                if m_block is None:
                    return s2_min
                block_idx = int(m_block.group(1))
                if stage_block_counts is not None and 2 in stage_block_counts:
                    n_blocks = max(1, int(stage_block_counts[2]))
                    span = max(0, s2_max - s2_min)
                    scaled = s2_min + int(round(((block_idx + 1) / float(n_blocks)) * span))
                    return max(s2_min, min(s2_max, scaled))
                return min(s2_max, s2_min + (block_idx // 3))
            return max_backbone_layer
        # Generic timm ViT / Swin / EVA / CAFormer block depth fallback
        m_layer = re.search(r"(?:layers|blocks)[_.](\d+)", param_name)
        if m_layer is not None:
            l_idx = int(m_layer.group(1))
            if stage_block_counts is not None and -1 in stage_block_counts:
                n_layers = max(1, int(stage_block_counts[-1]))
                span = max(0, max_backbone_layer - 1)
                scaled = 1 + int(round(((l_idx + 1) / float(n_layers)) * span))
                return max(1, min(max_backbone_layer, scaled))
            return min(max_backbone_layer, 1 + l_idx // 2)
        return max_backbone_layer // 2
    if param_name.startswith("fusion.") or param_name.startswith("high_freq_branch."):
        return max_backbone_layer + 1
    return max_backbone_layer + 2


def build_llrd_param_groups(
    model: nn.Module,
    base_lr: float = 2.0e-4,
    head_lr: float = 6.0e-4,
    llrd: float = 0.75,
    weight_decay: float = 0.05,
    max_backbone_layer: int = 12,
) -> List[Dict[str, Any]]:
    """
    Constructs AdamW parameter groups with block-count-aware Layer-wise Learning Rate Decay
    (LLRD) and automatic zero weight-decay exclusion for 1D biases, LayerNorm/GroupNorm, GRN,
    LayerScale gammas, and positional embeddings.

    Early ConvNeXt-V2/RepViT epidermal filters receive lr = base_lr * (llrd ** (max_layer - depth)),
    while stage-2 block depths automatically span [3 .. max_backbone_layer - 1] proportionally to
    each backbone's true block count (`convnextv2_pico` 6 blocks, `repvit_m1_5` 24 blocks,
    `convnextv2_base` 27 blocks) so shallow Edge CNNs are never over-attenuated.
    """
    decay_rate = float(max(0.1, min(1.0, llrd)))
    stage_block_counts = _collect_backbone_stage_block_counts(model)
    buckets: Dict[Tuple[int, float, float], List[nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        depth = _infer_layer_depth_id(
            name,
            max_backbone_layer=max_backbone_layer,
            stage_block_counts=stage_block_counts,
        )
        if depth >= max_backbone_layer + 2:
            lr = float(head_lr)
        elif depth == max_backbone_layer + 1:
            lr = float(head_lr * math.sqrt(decay_rate))
        else:
            exponent = max(0, max_backbone_layer - depth)
            lr = float(base_lr * (decay_rate ** exponent))

        low = name.lower()
        no_decay = (
            param.ndim <= 1
            or name.endswith(".bias")
            or any(
                tok in low
                for tok in (
                    "norm",
                    "grn",
                    "gamma",
                    "beta",
                    "pos_embed",
                    "sym_gate",
                    "residual_gate",
                    "hf_gate",
                    "mode_gate",
                    "hier_interval_scale",
                )
            )
        )
        wd = 0.0 if no_decay else float(weight_decay)
        key = (depth, round(lr, 12), wd)
        buckets.setdefault(key, []).append(param)

    groups: List[Dict[str, Any]] = []
    for (depth, lr, wd), params in sorted(buckets.items(), key=lambda item: (item[0][0], item[0][2])):
        groups.append({
            "params": params,
            "lr": lr,
            "base_lr": lr,
            "weight_decay": wd,
            "layer_depth": depth,
        })
    return groups

