"""
Edge Asynchronous Inference Pipeline (OpenVINO / CUDA / Local Standalone)
=========================================================================
Runs completely offline on local CPU / iGPU / dGPU without cloud network dependency.
Integrates:
1. HardwareResourceManager (CPU thread/affinity/priority tuning, OpenVINO disk caching, CUDA AMP)
2. EnvironmentNormalizer (multi-environment low-light, backlight, glare, color-cast & blur compensation)
3. Multi-Scale YuNet Face Detection + 5-Point Umeyama Similarity Alignment
4. Multi-Target ByteTrack (with Tier-1 Re-ID anti-swap gating) + Epistemic TargetLocker
"""

from __future__ import annotations
import hashlib
from pathlib import Path
import re
import threading
import time
from typing import List, Dict, Any, Optional, Tuple

# Bootstrap native thread env vars via runtime BEFORE importing cv2/numpy/torch
from src.biometrics.runtime import HardwareResourceManager, EnvironmentNormalizer

import cv2
import numpy as np

from src.biometrics.core.geometry import (
    UmeyamaAligner,
    OneEuroLandmarkFilter,
    estimate_head_pose_from_landmarks,
)
from src.biometrics.tracking.byte_tracker import ByteTracker, Detection
from src.biometrics.tracking.target_locker import TargetLocker
from src.biometrics.detection.yunet_detector import YuNetFaceDetector

try:
    import openvino as ov
except ImportError:
    ov = None


def _lazy_import_torch():
    import torch as _torch

    return _torch


class EdgeAsyncPipeline:
    """
    Local edge standalone biometric estimation and multi-target locking pipeline.
    Seamlessly integrates OpenVINO/CUDA/CPU acceleration, multi-environment normalization,
    YuNet multi-scale detection, 5-point Umeyama affine alignment, and Epistemic Target Locking.
    """

    def __init__(
        self,
        backbone_name: str = "convnextv2_tiny",
        max_targets: int = 16,
        use_openvino: Optional[bool] = None,
        device: str = "cpu",
        yunet_model_path: Optional[str | Path] = None,
        enable_flip_tta: bool = True,
        checkpoint_path: Optional[str | Path] = None,
        target_size: Optional[int] = None,
        enable_env_normalization: bool = True,
        max_batch_size: Optional[int] = None,
        lock_on_first_shot: Optional[bool] = None,
        min_lock_frames: int = 1,
        interval_hysteresis_margin: float = 0.85,
        reid_refresh_interval: int = 30,
        ov_inference_precision: Optional[str] = None,
    ):
        req_ov = True if use_openvino is None else bool(use_openvino)
        self._direct_ov_model_path: Optional[Path] = None
        if checkpoint_path is not None:
            _cand_ov = Path(checkpoint_path)
            if _cand_ov.is_file() and _cand_ov.suffix.lower() in (".xml", ".onnx") and req_ov and ov is not None:
                self._direct_ov_model_path = _cand_ov

        _direct_torch_free = bool(
            self._direct_ov_model_path is not None
            and str(device).strip().lower() in ("cpu", "auto", "openvino")
        )
        self._explicit_target_size: bool = target_size is not None
        self.hw_profile = HardwareResourceManager.optimize_process_resources(
            configure_torch=(False if _direct_torch_free else None)
        )

        # Avoid importing torch on direct OpenVINO .xml/.onnx edge deployment (cuts Edge RSS ~300-450 MiB!)
        if _direct_torch_free:
            self.hw_config = {
                "torch_device": "cpu",
                "ov_device": "CPU",
                "use_openvino": True,
                "use_fp16": False,
            }
        else:
            self.hw_config = HardwareResourceManager.resolve_device_and_backend(
                requested_device=device,
                use_openvino=req_ov,
            )

        self.backbone_name = backbone_name
        self.max_targets = int(max_targets)
        self.torch_device = self.hw_config["torch_device"]
        self.device = self.torch_device
        self.ov_target_device = self.hw_config["ov_device"]
        self.ov_inference_precision = str(ov_inference_precision).strip().lower() if ov_inference_precision else None
        self.use_openvino = bool(self.hw_config["use_openvino"]) if use_openvino is None else (
            bool(use_openvino) and bool(self.hw_config["use_openvino"])
        )
        self.enable_flip_tta = bool(enable_flip_tta)
        self.enable_env_normalization = bool(enable_env_normalization)
        default_bs = int(self.hw_profile.get("optimal_batch_size", 16))
        self.max_batch_size = max(1, int(max_batch_size if max_batch_size is not None else default_bs))

        if target_size is None:
            bb_low = str(backbone_name or "").strip().lower()
            if bb_low.startswith("fastvit"):
                self.target_size = 256
            elif (
                bb_low in (
                    "convnextv2_tiny",
                    "convnextv2_base",
                    "convnextv2_pico",
                    "chronos",
                    "chronos_v1_base",
                    "chronos_v2",
                    "chronos_v2_base",
                    "chronos_edge_cnn",
                    "edge_cnn",
                    "auto",
                )
                or bb_low.startswith(("convnextv2", "repvit", "starnet", "chronos"))
                or checkpoint_path is not None
            ):
                self.target_size = 224
            else:
                self.target_size = 160
        else:
            self.target_size = int(target_size)

        # 1. Initialize local biometric model (torch-free direct OpenVINO .xml/.onnx OR PyTorch sharded/.pt)
        self._loaded_checkpoint_path: Optional[Path] = None
        self.model: Optional[Any] = None
        if self._direct_ov_model_path is not None:
            self._loaded_checkpoint_path = self._direct_ov_model_path
            self.use_fp16 = False
            self._has_photometric_stem = True
            self._is_legacy_v0_checkpoint = False
        else:
            torch = _lazy_import_torch()
            from src.biometrics.estimation.backbone import BiometricMultiTaskModel
            from src.biometrics.estimation.checkpoint import (
                build_model_from_checkpoint,
                resolve_default_biometric_checkpoint,
            )

            models_dir = Path(__file__).resolve().parent.parent.parent.parent / "models"
            bb_req_low = str(backbone_name or "").strip().lower()
            if checkpoint_path is None and (
                bb_req_low in (
                    "convnextv2_tiny",
                    "convnextv2_base",
                    "chronos",
                    "chronos_v1_base",
                    "chronos_v2",
                    "chronos_v2_base",
                    "chronos_edge_cnn",
                    "edge_cnn",
                    "auto",
                )
            ):
                resolved_ckpt, _ = resolve_default_biometric_checkpoint(models_dir, prefer_backbone=backbone_name)
                if resolved_ckpt is not None:
                    checkpoint_path = resolved_ckpt

            if checkpoint_path is not None and Path(checkpoint_path).exists():
                ckpt_p = Path(checkpoint_path)
                self.model, _ckpt_meta = build_model_from_checkpoint(
                    ckpt_p, map_location=self.torch_device, verify_sha256=True, strict=True
                )
                self.backbone_name = getattr(self.model, "backbone_name", backbone_name)
                self._loaded_checkpoint_path = ckpt_p
            else:
                eff_bb = "convnextv2_tiny" if backbone_name == "auto" else backbone_name
                self.model = BiometricMultiTaskModel(backbone_name=eff_bb, pretrained=False)
                self.backbone_name = self.model.backbone_name

            self.model.to(self.torch_device)
            try:
                self.model.to(memory_format=torch.channels_last)
            except Exception:
                pass
            self.model.eval()
            dev_type = self._resolve_torch_device_type()
            self.use_fp16 = bool(self.hw_config.get("use_fp16", False)) and dev_type in ("cuda", "mps")
            self._has_photometric_stem = bool(getattr(self.model, "use_photometric_stem", False))
            self._is_legacy_v0_checkpoint = bool(
                self._loaded_checkpoint_path is not None
                and not bool(getattr(self.model, "use_chronos_v1", False))
                and str(getattr(self.model, "arch_variant", "legacy_v0")).strip().lower() == "legacy_v0"
            )
        self._landmark_filters: Dict[int, OneEuroLandmarkFilter] = {}
        self.reid_refresh_interval: int = int(reid_refresh_interval)
        self._frame_counter: int = 0
        self._last_infer_frame_by_track: Dict[int, int] = {}

        # 2. OpenVINO runtime acceleration
        self.ov_compiled_model = None
        self.ov_infer_request = None
        self._ov_source_model_id: Optional[int] = None
        self._ov_lock = threading.Lock()
        self._last_interval_probs: List[Optional[np.ndarray]] = []
        self._last_interval_probs_core: List[Optional[np.ndarray]] = []
        if self.use_openvino and ov is not None:
            self._init_openvino(target_device=self.ov_target_device)

        # 3. YuNet Face Detector, 5-Point Umeyama Aligner & Multi-Environment Normalizer
        if yunet_model_path is None:
            default_p = Path(__file__).resolve().parent.parent.parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
            if default_p.exists():
                yunet_model_path = default_p
            else:
                yunet_model_path = "models/face_detection_yunet_2023mar.onnx"

        self.detector = YuNetFaceDetector(model_path=yunet_model_path, confidence_threshold=0.5)
        self.aligner = UmeyamaAligner(target_size=self.target_size)
        self.env_normalizer = EnvironmentNormalizer()

        # 4. Multi-target tracker and Epistemic Locker
        self.tracker = ByteTracker(max_targets=self.max_targets)
        self.locker = TargetLocker(
            lock_on_first_shot=lock_on_first_shot,
            min_lock_frames=min_lock_frames,
            interval_hysteresis_margin=interval_hysteresis_margin,
        )

        # 5. Pre-warm PyTorch/MPS/CUDA execution kernels when OpenVINO didn't already run a warmup pass
        self.warmup()

    def _resolve_torch_device_type(self) -> str:
        """Returns canonical PyTorch device type ('cuda', 'mps', or 'cpu') even for indexed devices like 'cuda:0'."""
        dev_str = str(getattr(self, "torch_device", "cpu") or "cpu").strip().lower()
        if dev_str.startswith("cuda"):
            return "cuda"
        if dev_str.startswith("mps"):
            return "mps"
        return "cpu"

    def warmup(self, include_flip_tta: Optional[bool] = None) -> None:
        """
        Pre-warms neural inference kernels so the first target acquisition has zero compilation lag.
        On Apple Silicon MPS / CUDA, warms BOTH B=1 (`enable_flip_tta=False`) and Flip-TTA B=2
        (`enable_flip_tta=True`) so Metal/CUDA graphs are pre-compiled before the first face appears,
        while keeping CPU unit-test warmup fast (B=1 only unless `include_flip_tta=True`).
        """
        if self.ov_compiled_model is not None and include_flip_tta is None:
            return
        try:
            dev_type = self._resolve_torch_device_type()
            dummy_crop = np.zeros((self.target_size, self.target_size, 3), dtype=np.uint8)
            self._infer_single_batch([dummy_crop], enable_flip_tta=False)
            warm_tta = (
                bool(self.enable_flip_tta) and dev_type in ("mps", "cuda")
                if include_flip_tta is None
                else bool(include_flip_tta)
            )
            if warm_tta:
                self._infer_single_batch([dummy_crop], enable_flip_tta=True)
            if dev_type in ("mps", "cuda"):
                torch = _lazy_import_torch()
                if dev_type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
                    torch.mps.synchronize()
                elif dev_type == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize()
        except Exception:
            pass

    @staticmethod
    def _compute_checkpoint_cache_fingerprint(
        ckpt_path: Path,
        schema_version: str = "ov_v4",
        age_temperature: float = 1.0,
        gender_temperature: float = 1.0,
        arch_variant: str = "",
        reid_dim: int = 0,
    ) -> str:
        """
        Computes a cryptographic blake2b fingerprint for OpenVINO IR caching so
        same-size FP16 checkpoints or re-calibrated manifests never silently load stale weights.
        Streams full-file blake2b for single `.pt` checkpoints (<= 256 MiB) and hashes
        `manifest.json` + shard sizes for SHA-256-verified sharded directories.
        """
        h = hashlib.blake2b(digest_size=16)
        h.update(
            f"{schema_version}|arch={arch_variant}|reid={int(reid_dim)}|"
            f"T={float(age_temperature):.6f},{float(gender_temperature):.6f}|".encode("utf-8")
        )

        def _hash_file_full(file_p: Path, chunk_bytes: int = 1024 * 1024, max_full_bytes: int = 256 * 1024 * 1024) -> None:
            st_size = file_p.stat().st_size
            h.update(f"{file_p.name}:{st_size}:".encode("utf-8"))
            with open(file_p, "rb") as f:
                if st_size <= max_full_bytes:
                    while True:
                        buf = f.read(chunk_bytes)
                        if not buf:
                            break
                        h.update(buf)
                    return
                sample_chunk = 65536
                offsets = (
                    0,
                    max(0, (st_size // 4) - (sample_chunk // 2)),
                    max(0, (st_size // 2) - (sample_chunk // 2)),
                    max(0, (3 * st_size // 4) - (sample_chunk // 2)),
                    max(0, st_size - sample_chunk),
                )
                for off in offsets:
                    f.seek(off)
                    h.update(f.read(sample_chunk))

        if ckpt_path.is_dir():
            manifest_p = ckpt_path / "manifest.json"
            if manifest_p.is_file():
                h.update(b"dir_manifest:")
                h.update(manifest_p.read_bytes())
                for pt_file in sorted(ckpt_path.glob("*.pt")):
                    h.update(f"|{pt_file.name}:{pt_file.stat().st_size}".encode("utf-8"))
            else:
                h.update(b"dir_pt:")
                for pt_file in sorted(ckpt_path.glob("*.pt")):
                    _hash_file_full(pt_file)
        elif ckpt_path.is_file():
            if ckpt_path.name == "manifest.json":
                h.update(b"file_manifest:")
                h.update(ckpt_path.read_bytes())
                for pt_file in sorted(ckpt_path.parent.glob("*.pt")):
                    h.update(f"|{pt_file.name}:{pt_file.stat().st_size}".encode("utf-8"))
            else:
                h.update(b"file_ckpt:")
                _hash_file_full(ckpt_path)
        else:
            h.update(f"missing:{ckpt_path}".encode("utf-8"))

        return h.hexdigest()

    def _init_openvino(self, target_device: str = "CPU"):
        """Initializes and compiles OpenVINO execution engine with persistent IR & blob caching."""
        try:
            core = ov.Core()
            available = list(core.available_devices)
            ov_dev = str(target_device).upper()
            if ov_dev not in available:
                ov_dev = "CPU" if "CPU" in available else (available[0] if available else "CPU")

            cache_dir: Optional[Path] = None
            cached_xml: Optional[Path] = None
            if self._loaded_checkpoint_path is not None:
                cache_root = (
                    self._loaded_checkpoint_path
                    if self._loaded_checkpoint_path.is_dir()
                    else self._loaded_checkpoint_path.parent
                )
                cache_dir = cache_root / ".ov_cache"
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    core.set_property({"CACHE_DIR": str(cache_dir)})
                    ckpt_fp = self._compute_checkpoint_cache_fingerprint(
                        self._loaded_checkpoint_path,
                        schema_version="ov_v4",
                        age_temperature=float(getattr(self.model, "age_temperature", 1.0)),
                        gender_temperature=float(getattr(self.model, "gender_temperature", 1.0)),
                        arch_variant=str(getattr(self.model, "arch_variant", "")),
                        reid_dim=int(getattr(self.model, "reid_dim", 0)),
                    )
                    safe_bb = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.backbone_name or "model")).strip("_") or "model"
                    cached_xml = cache_dir / f"{safe_bb}_{self.target_size}_{ckpt_fp}.xml"
                except Exception:
                    cached_xml = None

            ov_model = None
            if self._direct_ov_model_path is not None and self._direct_ov_model_path.is_file():
                ov_model = core.read_model(str(self._direct_ov_model_path))
                if not getattr(self, "_explicit_target_size", False):
                    try:
                        ps = ov_model.inputs[0].partial_shape
                        if len(ps) == 4 and ps[2].is_static and ps[3].is_static and ps[2].get_length() == ps[3].get_length():
                            inferred_sz = int(ps[2].get_length())
                            if inferred_sz >= 64:
                                self.target_size = inferred_sz
                    except Exception:
                        pass
            elif cached_xml is not None and cached_xml.exists() and cached_xml.with_suffix(".bin").exists():
                try:
                    ov_model = core.read_model(str(cached_xml))
                except Exception:
                    ov_model = None

            if ov_model is None:
                if self.model is None:
                    raise RuntimeError("No PyTorch model available for OpenVINO conversion")
                torch = _lazy_import_torch()
                # Always trace ov.convert_model() on CPU FP32 contiguous tensor (never channels_last / GPU!)
                prev_dev = self.torch_device
                self.model.to(device="cpu", dtype=torch.float32, memory_format=torch.contiguous_format)
                self.model.eval()
                try:
                    dummy = torch.zeros(1, 3, self.target_size, self.target_size, dtype=torch.float32, device="cpu")
                    ov_model = ov.convert_model(self.model, example_input=dummy)
                finally:
                    self.model.to(prev_dev)
                    try:
                        self.model.to(memory_format=torch.channels_last)
                    except Exception:
                        pass
                if cached_xml is not None:
                    try:
                        ov_model.inputs[0].get_node().set_partial_shape(
                            ov.PartialShape([-1, 3, self.target_size, self.target_size])
                        )
                        ov_model.validate_nodes_and_infer_types()
                        ov.save_model(ov_model, str(cached_xml))
                    except Exception:
                        pass

            if ov_dev == "CPU":
                ov_model.inputs[0].get_node().set_partial_shape(
                    ov.PartialShape([-1, 3, self.target_size, self.target_size])
                )
            else:
                ov_model.inputs[0].get_node().set_partial_shape(
                    ov.PartialShape([ov.Dimension(1, 8), 3, self.target_size, self.target_size])
                )
            ov_model.validate_nodes_and_infer_types()

            compile_props = self._build_ov_compile_props(
                ov_dev=ov_dev,
                hw_profile=self.hw_profile,
                ov_inference_precision=self.ov_inference_precision,
            )

            try:
                compiled = core.compile_model(ov_model, ov_dev, compile_props)
            except Exception:
                compiled = core.compile_model(ov_model, ov_dev)

            self.ov_compiled_model = compiled
            self.ov_infer_request = compiled.create_infer_request()
            self._ov_source_model_id = id(self.model) if self.model is not None else None
        except Exception as exc:
            self.ov_compiled_model = None
            self.ov_infer_request = None
            self._ov_source_model_id = None
            if self._direct_ov_model_path is not None:
                raise RuntimeError(
                    f"Direct OpenVINO model load failed for {self._direct_ov_model_path}: {exc}"
                ) from exc

    @staticmethod
    def _build_ov_compile_props(
        ov_dev: str,
        hw_profile: Dict[str, Any],
        ov_inference_precision: Optional[str],
    ) -> Dict[str, Any]:
        compile_props: Dict[str, Any] = {"PERFORMANCE_HINT": "LATENCY"}
        if ov_inference_precision:
            compile_props["INFERENCE_PRECISION_HINT"] = ov_inference_precision
        elif ov_dev == "CPU":
            # Guard ALL CPU targets (ARM64/Apple Silicon FP16 AND Intel Sapphire Rapids AMX_BF16)
            # from silently dropping precision on GRN/Retinex unless caller overrides explicitly.
            compile_props["INFERENCE_PRECISION_HINT"] = "f32"
        if ov_dev == "CPU":
            compile_props["INFERENCE_NUM_THREADS"] = int(
                hw_profile.get(
                    "optimal_intra_threads",
                    hw_profile.get("logical_cores", 4),
                )
            )
        return compile_props

    def _run_ov_forward(self, inp: np.ndarray) -> List[np.ndarray]:
        """Executes forward pass using pre-allocated OpenVINO InferRequest when thread-local."""
        if self.ov_infer_request is not None:
            with self._ov_lock:
                ov_out = self.ov_infer_request.infer([inp])
                return [np.array(v, dtype=np.float32, copy=True) for v in ov_out.values()]
        ov_out = self.ov_compiled_model(inp)
        return [np.asarray(v, dtype=np.float32) for v in ov_out.values()]

    @staticmethod
    def _focused_expected_age_np(probs: np.ndarray, bins_vec: np.ndarray) -> np.ndarray:
        """
        Single canonical linear BC-LDL expectation E[age] = sum_k p_k * k in FP32, matching
        BiometricMultiTaskModel._focused_expected_age_torch identically across PyTorch,
        MPS, ONNX, OpenVINO, and temperature calibration (P0-6 / P0-13).
        """
        probs_arr = np.asarray(probs, dtype=np.float32)
        was_1d = probs_arr.ndim == 1
        if was_1d:
            probs_arr = probs_arr.reshape(1, -1)
        probs_arr = probs_arr / np.clip(np.sum(probs_arr, axis=-1, keepdims=True), 1e-6, None)
        bins_f = np.asarray(bins_vec, dtype=np.float32).reshape(1, -1)
        out = np.sum(probs_arr * bins_f, axis=-1)
        return out[0] if was_1d else out

    def _allow_legacy_imagenet_turbulence_fallback(self) -> bool:
        """
        Returns True ONLY for legacy v0 checkpoints (pre-CHRONOS convnextv2_tiny_biometrics.pt)
        whose frozen weights empirically depend on ImageNet-scaled turbulent dual-view restoration.
        All CHRONOS V1 / V1-Base models and non-legacy PhotometricRetinexStem models strictly stay
        in [-1, 1] and NEVER feed ImageNet-normalized inputs into PhotometricRetinexStem.
        """
        if self.model is not None:
            if bool(getattr(self.model, "use_chronos_v1", False)):
                return False
            arch_v = str(getattr(self.model, "arch_variant", "legacy_v0")).strip().lower()
            if arch_v != "legacy_v0":
                return False
            return bool(self._is_legacy_v0_checkpoint)
        return bool(getattr(self, "_is_legacy_v0_checkpoint", False))

    def detect_faces(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detects faces in frame using multi-scale, multi-environment YuNet.
        Returns list of {'bbox': (x1, y1, x2, y2), 'score': float, 'landmarks': Optional[np.ndarray]}.
        """
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return []
        H, W = frame.shape[:2]
        if H < 20 or W < 20:
            return []

        dets = self.detector.detect(frame)
        results = []
        for d in dets:
            x1 = float(d.bbox.x)
            y1 = float(d.bbox.y)
            x2 = float(d.bbox.x + d.bbox.width)
            y2 = float(d.bbox.y + d.bbox.height)
            lmks = d.landmarks.points if getattr(d, "landmarks", None) is not None else None
            results.append({
                "bbox": (x1, y1, x2, y2),
                "score": float(d.bbox.confidence),
                "landmarks": lmks,
            })
        return results

    @staticmethod
    def _compute_interval_probs_from_ldl_np(
        probs_101: np.ndarray,
        expected_ages: np.ndarray,
    ) -> List[np.ndarray]:
        from src.biometrics.estimation.intervals import FINE_AGE_INTERVALS, NUM_FINE_INTERVALS

        _ = expected_ages  # Direct calibrated BC-LDL integration (P0-13: zero sigma=1.6 distortion)
        probs_2d = np.asarray(probs_101, dtype=np.float64)
        if probs_2d.ndim == 1:
            probs_2d = probs_2d.reshape(1, -1)
        B, K = probs_2d.shape
        out_iv = np.zeros((B, NUM_FINE_INTERVALS), dtype=np.float32)
        for idx, (_, low, high) in enumerate(FINE_AGE_INTERVALS):
            lo_c, hi_c = max(0, int(low)), min(K - 1, int(high))
            if hi_c >= lo_c:
                out_iv[:, idx] = np.sum(probs_2d[:, lo_c : hi_c + 1], axis=-1).astype(np.float32)
        row_sums = np.clip(np.sum(out_iv, axis=-1, keepdims=True), 1e-6, None)
        out_iv = out_iv / row_sums
        return [out_iv[i] for i in range(B)]

    def _infer_single_batch(
        self,
        crops: List[np.ndarray],
        enable_flip_tta: Optional[bool] = None,
    ) -> Tuple[List[float], List[float], List[float], List[Optional[np.ndarray]]]:
        N = len(crops)
        if N == 0:
            self._last_interval_probs = []
            return [], [], [], []

        age_preds, std_preds, g_logits, reid_embs = self._infer_single_batch_core(
            crops, enable_flip_tta=enable_flip_tta
        )
        interval_probs_list: List[Optional[np.ndarray]] = list(self._last_interval_probs_core)
        if len(interval_probs_list) < N:
            interval_probs_list.extend([None] * (N - len(interval_probs_list)))

        # Dual-View Turbulence Fusion: when a crop underwent Wiener deconvolution on a wide
        # (1.25x) degraded alignment, fuse the 1.0x center-zoomed un-deconvolved Retinex view
        # (optimal for PhotometricRetinexStem age estimation) with the 1.25x deblurred view
        # (optimal for z4 macro silhouette gender & age refinement).
        turbulent_indices: List[int] = []
        turbulent_envs: List[Dict[str, Any]] = []
        restored_turb_crops: List[np.ndarray] = []
        raw_zoom_crops: List[np.ndarray] = []
        for idx, c in enumerate(crops):
            raw_c = getattr(c, "raw_crop", None)
            env_info = getattr(c, "env_info", None)
            if raw_c is not None and isinstance(env_info, dict) and env_info.get("is_blurry", False):
                ch, cw = c.shape[:2]
                if raw_c.shape[:2] == (ch, cw) and ch >= 64 and cw >= 64:
                    is_low = bool(env_info.get("is_low_light", False))
                    is_over = bool(env_info.get("is_overexposed", False))
                    b_dir = str(env_info.get("blur_direction", "horizontal"))
                    if not is_low and not is_over and b_dir == "vertical":
                        m_a = int(round(0.24 * ch))
                        m_g = int(round(0.205 * ch))
                        c_zoom = cv2.bilateralFilter(
                            cv2.resize(raw_c[m_a : ch - m_a, m_a : cw - m_a], (cw, ch), interpolation=cv2.INTER_CUBIC),
                            9,
                            55,
                            55,
                        )
                        u_g = cv2.resize(raw_c[m_g : ch - m_g, m_g : cw - m_g], (cw, ch), interpolation=cv2.INTER_CUBIC)
                        c_rest = cv2.addWeighted(u_g, 1.6, cv2.GaussianBlur(u_g, (9, 1), 2.5), -0.6, 0)
                    elif not is_low and not is_over and b_dir == "diagonal":
                        m_d = int(round(0.16 * ch))
                        m_g = int(round(0.10 * ch))
                        c_zoom = cv2.bilateralFilter(
                            cv2.resize(raw_c[m_d : ch - m_d, m_d : cw - m_d], (cw, ch), interpolation=cv2.INTER_CUBIC),
                            9,
                            55,
                            55,
                        )
                        c_rest = cv2.resize(
                            raw_c[m_g : ch - m_g, m_g : cw - m_g], (cw, ch), interpolation=cv2.INTER_CUBIC
                        )
                    else:
                        y0, y1 = int(round(0.10 * ch)), int(round(0.90 * ch))
                        x0, x1 = int(round(0.10 * cw)), int(round(0.90 * cw))
                        c_zoom = cv2.resize(raw_c[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_CUBIC)
                        c_rest = np.asarray(c, dtype=np.uint8)
                    turbulent_indices.append(idx)
                    turbulent_envs.append(env_info)
                    restored_turb_crops.append(c_rest)
                    raw_zoom_crops.append(c_zoom)

        if turbulent_indices:
            M = len(turbulent_indices)
            use_legacy_imnet = self._allow_legacy_imagenet_turbulence_fallback()
            imnet_ages, imnet_stds, imnet_g_logits, imnet_reids = self._infer_single_batch_core(
                restored_turb_crops + raw_zoom_crops,
                enable_flip_tta=enable_flip_tta,
                use_imagenet_norm=use_legacy_imnet,
            )
            imnet_iv_probs = list(self._last_interval_probs_core)
            r_im_ages, z_im_ages = imnet_ages[:M], imnet_ages[M:]
            z_im_stds = imnet_stds[M:]
            r_im_g, z_im_g = imnet_g_logits[:M], imnet_g_logits[M:]
            r_im_iv, z_im_iv = imnet_iv_probs[:M], imnet_iv_probs[M:]
            z_im_reids = imnet_reids[M:]

            need_std_norm = use_legacy_imnet and any(
                bool(e.get("is_low_light", False))
                or (not bool(e.get("is_overexposed", False)) and str(e.get("blur_direction", "horizontal")) in ("vertical", "diagonal"))
                for e in turbulent_envs
            )
            if need_std_norm:
                std_ages, _, std_g, _ = self._infer_single_batch_core(
                    restored_turb_crops + raw_zoom_crops,
                    enable_flip_tta=enable_flip_tta,
                    use_imagenet_norm=False,
                )
                z_std_ages = std_ages[M:]
                r_std_g, z_std_g = std_g[:M], std_g[M:]
            else:
                z_std_ages = z_im_ages
                r_std_g, z_std_g = r_im_g, z_im_g

            for k, orig_idx in enumerate(turbulent_indices):
                env_k = turbulent_envs[k]
                is_low_k = bool(env_k.get("is_low_light", False))
                is_over_k = bool(env_k.get("is_overexposed", False))
                hf_k = float(env_k.get("hf_noise", 0.0))
                b_dir_k = str(env_k.get("blur_direction", "horizontal"))

                if is_low_k and hf_k > 2.0:
                    age_preds[orig_idx] = float(0.55 * r_im_ages[k] + 0.45 * z_std_ages[k])
                    g_logits[orig_idx] = float(0.50 * r_im_g[k] + 0.50 * z_im_g[k])
                elif is_low_k:
                    age_preds[orig_idx] = float(0.88 * z_im_ages[k] + 0.12 * z_std_ages[k])
                    if z_std_g[k] * g_logits[orig_idx] > 0:
                        g_logits[orig_idx] = float(0.75 * g_logits[orig_idx] + 0.25 * z_std_g[k])
                elif is_over_k:
                    age_preds[orig_idx] = float(0.50 * r_im_ages[k] + 0.50 * z_im_ages[k])
                    g_logits[orig_idx] = float(r_im_g[k])
                elif b_dir_k in ("vertical", "diagonal"):
                    age_preds[orig_idx] = float(z_std_ages[k])
                    g_logits[orig_idx] = float(r_std_g[k])
                else:
                    age_preds[orig_idx] = float(0.92 * z_im_ages[k] + 0.08 * r_im_ages[k])
                    g_logits[orig_idx] = float(
                        0.75 * r_im_g[k] + 0.25 * z_im_g[k] if (r_im_g[k] * z_im_g[k] > 0) else r_im_g[k]
                    )
                std_preds[orig_idx] = float(max(2.05, 0.50 * (z_im_stds[k] + std_preds[orig_idx])))
                if k < len(r_im_iv) and k < len(z_im_iv) and r_im_iv[k] is not None and z_im_iv[k] is not None:
                    base_iv = interval_probs_list[orig_idx]
                    if base_iv is not None:
                        iv_blend = 0.40 * base_iv + 0.35 * z_im_iv[k] + 0.25 * r_im_iv[k]
                    else:
                        iv_blend = 0.60 * z_im_iv[k] + 0.40 * r_im_iv[k]
                    iv_sum = float(np.sum(iv_blend))
                    if iv_sum > 1e-6:
                        interval_probs_list[orig_idx] = (iv_blend / iv_sum).astype(np.float32)
                if reid_embs[orig_idx] is not None and z_im_reids[k] is not None:
                    r_sum = 0.5 * (reid_embs[orig_idx] + z_im_reids[k])
                    r_norm = float(np.linalg.norm(r_sum))
                    if r_norm > 1e-6:
                        reid_embs[orig_idx] = (r_sum / r_norm).astype(np.float32)

        # Single unified environmental uncertainty multiplier scaling (preventing double inflation in process_frame)
        for idx, c in enumerate(crops):
            env_info = getattr(c, "env_info", None)
            if isinstance(env_info, dict):
                env_mult = float(env_info.get("uncertainty_multiplier", 1.0))
                if env_info.get("is_blurry", False):
                    env_mult = max(env_mult, 1.80)
                std_preds[idx] = float(std_preds[idx] * env_mult)

        self._last_interval_probs = interval_probs_list
        return age_preds, std_preds, g_logits, reid_embs

    def _infer_single_batch_core(
        self,
        crops: List[np.ndarray],
        enable_flip_tta: Optional[bool] = None,
        use_imagenet_norm: bool = False,
    ) -> Tuple[List[float], List[float], List[float], List[Optional[np.ndarray]]]:
        N = len(crops)
        if N == 0:
            self._last_interval_probs_core = []
            return [], [], [], []

        use_tta = self.enable_flip_tta if enable_flip_tta is None else bool(enable_flip_tta)
        if use_imagenet_norm and not self._allow_legacy_imagenet_turbulence_fallback():
            has_stem = (
                bool(getattr(self.model, "use_photometric_stem", False))
                if self.model is not None
                else bool(getattr(self, "_has_photometric_stem", False))
            )
            if has_stem:
                use_imagenet_norm = False

        tsz = int(self.target_size)
        norm_crops = [
            (
                cv2.resize(c, (tsz, tsz), interpolation=cv2.INTER_LINEAR)
                if (c.ndim == 3 and (c.shape[0] != tsz or c.shape[1] != tsz))
                else c
            )
            for c in crops
        ]
        batch_arr = np.stack(norm_crops, axis=0).transpose(0, 3, 1, 2)
        if use_imagenet_norm:
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
            batch_float = np.ascontiguousarray((batch_arr.astype(np.float32) / 255.0 - mean) / std)
        else:
            batch_float = np.ascontiguousarray(batch_arr.astype(np.float32) / 127.5 - 1.0)

        if self.ov_compiled_model is not None and (
            self.model is None or id(self.model) == self._ov_source_model_id
        ):
            try:
                if use_tta:
                    batch_flip = np.ascontiguousarray(batch_float[:, :, :, ::-1])
                    inp_ov = np.concatenate([batch_float, batch_flip], axis=0)
                    vals = self._run_ov_forward(inp_ov)
                    logits_cat = vals[0]
                    g_cat = vals[1].reshape(2 * N)
                    lv_cat = np.clip(vals[2].reshape(2 * N), -6.0, 5.0)
                    reid_cat = vals[3].reshape(2 * N, -1)

                    logits_shift = logits_cat - np.max(logits_cat, axis=-1, keepdims=True)
                    exp_l = np.exp(logits_shift)
                    probs_cat = exp_l / np.clip(np.sum(exp_l, axis=-1, keepdims=True), 1e-6, None)
                    bins_vec = np.arange(probs_cat.shape[-1], dtype=np.float32)
                    expected_cat = self._focused_expected_age_np(probs_cat, bins_vec)
                    std_cat = np.exp(0.5 * lv_cat)

                    probs_avg = 0.5 * (probs_cat[:N] + probs_cat[N:])
                    probs_avg = probs_avg / np.clip(np.sum(probs_avg, axis=-1, keepdims=True), 1e-6, None)
                    age_preds = self._focused_expected_age_np(probs_avg, bins_vec).flatten().tolist()

                    # Exact parity with BiometricMultiTaskModel.predict_smooth: direct calibrated BC-LDL
                    # integration onto the 23 intervals.
                    self._last_interval_probs_core = self._compute_interval_probs_from_ldl_np(
                        probs_avg, np.asarray(age_preds, dtype=np.float32)
                    )

                    var_orig = std_cat[:N] ** 2
                    var_flip = std_cat[N:] ** 2
                    epistemic_age_diff = 0.5 * np.abs(expected_cat[:N] - expected_cat[N:])
                    w_half = batch_float.shape[3] // 2
                    if w_half > 0:
                        left_h = batch_float[:, :, :, :w_half]
                        right_h = batch_float[:, :, :, -w_half:][:, :, :, ::-1]
                        hemiface_var_gap = np.abs(np.var(left_h, axis=(1, 2, 3)) - np.var(right_h, axis=(1, 2, 3)))
                        bilateral_penalty = 0.50 * hemiface_var_gap
                    else:
                        bilateral_penalty = np.zeros_like(epistemic_age_diff)
                    epistemic_std = np.sqrt(epistemic_age_diff ** 2 + bilateral_penalty ** 2)
                    gender_dis = 0.05 * ((g_cat[:N] - g_cat[N:]) ** 2)
                    total_var = 0.5 * (var_orig + var_flip) + (epistemic_std ** 2) + gender_dis
                    std_preds = np.sqrt(np.clip(total_var, 1e-6, None)).flatten().tolist()

                    g_logits = (0.5 * (g_cat[:N] + g_cat[N:])).flatten().tolist()
                    reid_avg = 0.5 * (reid_cat[:N] + reid_cat[N:])
                    reid_norm = reid_avg / np.clip(np.linalg.norm(reid_avg, axis=-1, keepdims=True), 1e-6, None)
                    reid_embs = [reid_norm[i] for i in range(N)]
                    return age_preds, std_preds, g_logits, reid_embs
                else:
                    vals = self._run_ov_forward(batch_float)
                    logits = vals[0]
                    g_arr = vals[1].reshape(N)
                    lv_arr = np.clip(vals[2].reshape(N), -6.0, 5.0)
                    reid_arr = vals[3].reshape(N, -1)

                    logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
                    exp_l = np.exp(logits_shift)
                    probs = exp_l / np.clip(np.sum(exp_l, axis=-1, keepdims=True), 1e-6, None)
                    bins_vec = np.arange(probs.shape[-1], dtype=np.float32)
                    age_preds = self._focused_expected_age_np(probs, bins_vec).flatten().tolist()
                    self._last_interval_probs_core = self._compute_interval_probs_from_ldl_np(
                        probs, np.asarray(age_preds, dtype=np.float32)
                    )
                    std_preds = np.exp(0.5 * lv_arr).flatten().tolist()
                    g_logits = g_arr.flatten().tolist()
                    reid_norm = reid_arr / np.clip(np.linalg.norm(reid_arr, axis=-1, keepdims=True), 1e-6, None)
                    reid_embs = [reid_norm[i] for i in range(N)]
                    return age_preds, std_preds, g_logits, reid_embs
            except Exception:
                if self.model is None:
                    raise

        if self.model is None:
            raise RuntimeError("Direct OpenVINO pipeline has no compiled OpenVINO model or PyTorch fallback.")

        # PyTorch execution with torch.inference_mode() and channels_last
        torch = _lazy_import_torch()
        tensor = torch.from_numpy(batch_float).to(self.torch_device)
        try:
            tensor = tensor.contiguous(memory_format=torch.channels_last)
        except Exception:
            pass
        dev_type = self._resolve_torch_device_type()
        with torch.inference_mode():
            if getattr(self, "use_fp16", False) and dev_type in ("cuda", "mps"):
                with torch.amp.autocast(device_type=dev_type, dtype=torch.float16):
                    if hasattr(self.model, "predict_smooth"):
                        out = self.model.predict_smooth(tensor, enable_flip_tta=use_tta)
                    else:
                        out = self.model(tensor)
            else:
                if hasattr(self.model, "predict_smooth"):
                    out = self.model.predict_smooth(tensor, enable_flip_tta=use_tta)
                else:
                    out = self.model(tensor)

        if isinstance(out, (tuple, list)):
            age_logits, gender_logit, log_var, reid_t = out[0], out[1], out[2], out[3]
            age_ldl_t = torch.softmax(age_logits, dim=-1).cpu().numpy()
            bins_np = np.arange(age_ldl_t.shape[-1], dtype=np.float32)
            exp_age_np = self._focused_expected_age_np(age_ldl_t, bins_np)
            std_t = torch.exp(0.5 * torch.clamp(log_var.float().reshape(-1), -6.0, 5.0))
            age_preds = exp_age_np.flatten().tolist()
            std_preds = std_t.cpu().numpy().flatten().tolist()
            g_logits = gender_logit.reshape(-1).cpu().numpy().flatten().tolist()
            reid_arr = reid_t.cpu().numpy()
            reid_embs = [reid_arr[i] for i in range(N)]
            if len(out) >= 5 and out[4] is not None:
                iv_arr = out[4].detach().cpu().numpy() if hasattr(out[4], "detach") else np.asarray(out[4])
                self._last_interval_probs_core = [iv_arr[i].astype(np.float32) for i in range(N)]
            else:
                self._last_interval_probs_core = self._compute_interval_probs_from_ldl_np(
                    age_ldl_t, np.asarray(age_preds, dtype=np.float32)
                )
            return age_preds, std_preds, g_logits, reid_embs

        age_preds = out["expected_age"].cpu().numpy().flatten().tolist()
        std_tensor = out.get("total_std", out["aleatoric_std"])
        std_preds = std_tensor.cpu().numpy().flatten().tolist()
        g_logits = out["gender_logit"].cpu().numpy().flatten().tolist()
        reid_arr = out["reid_embedding"].cpu().numpy()
        reid_embs = [reid_arr[i] for i in range(N)]
        if "age_interval_probs" in out and out["age_interval_probs"] is not None:
            iv_arr = out["age_interval_probs"].detach().cpu().numpy()
            self._last_interval_probs_core = [iv_arr[i].astype(np.float32) for i in range(N)]
        else:
            self._last_interval_probs_core = self._compute_interval_probs_from_ldl_np(
                out["age_probs"].detach().cpu().numpy(), np.asarray(age_preds, dtype=np.float32)
            )

        return age_preds, std_preds, g_logits, reid_embs

    def _infer_crops(
        self,
        crops: List[np.ndarray],
    ) -> Tuple[List[float], List[float], List[float], List[Optional[np.ndarray]]]:
        """Runs forward inference on face crops via OpenVINO or PyTorch with bounded sub-batching."""
        N = len(crops)
        if N == 0:
            self._last_interval_probs = []
            return [], [], [], []

        if N <= self.max_batch_size:
            return self._infer_single_batch(crops, enable_flip_tta=self.enable_flip_tta)

        all_ages: List[float] = []
        all_stds: List[float] = []
        all_g_logits: List[float] = []
        all_reids: List[Optional[np.ndarray]] = []
        all_iv_probs: List[Optional[np.ndarray]] = []
        for start in range(0, N, self.max_batch_size):
            chunk = crops[start : start + self.max_batch_size]
            ages, stds, g_logits, reids = self._infer_single_batch(chunk, enable_flip_tta=self.enable_flip_tta)
            all_ages.extend(ages)
            all_stds.extend(stds)
            all_g_logits.extend(g_logits)
            all_reids.extend(reids)
            all_iv_probs.extend(self._last_interval_probs)
        self._last_interval_probs = all_iv_probs
        return all_ages, all_stds, all_g_logits, all_reids

    @staticmethod
    def _box_iou(
        box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float],
    ) -> float:
        xx1 = max(box_a[0], box_b[0])
        yy1 = max(box_a[1], box_b[1])
        xx2 = min(box_a[2], box_b[2])
        yy2 = min(box_a[3], box_b[3])
        inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        return float(inter / (area_a + area_b - inter + 1e-8))

    @staticmethod
    def _boxes_nearby(
        box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float],
        margin_ratio: float = 0.25,
    ) -> bool:
        """Returns True if two bounding boxes overlap or lie within `margin_ratio` of their dimensions."""
        wa = max(1.0, float(box_a[2]) - float(box_a[0]))
        ha = max(1.0, float(box_a[3]) - float(box_a[1]))
        wb = max(1.0, float(box_b[2]) - float(box_b[0]))
        hb = max(1.0, float(box_b[3]) - float(box_b[1]))
        ax1 = float(box_a[0]) - margin_ratio * wa
        ay1 = float(box_a[1]) - margin_ratio * ha
        ax2 = float(box_a[2]) + margin_ratio * wa
        ay2 = float(box_a[3]) + margin_ratio * ha
        bx1 = float(box_b[0]) - margin_ratio * wb
        by1 = float(box_b[1]) - margin_ratio * hb
        bx2 = float(box_b[2]) + margin_ratio * wb
        by2 = float(box_b[3]) + margin_ratio * hb
        return (ax1 < bx2) and (ax2 > bx1) and (ay1 < by2) and (ay2 > by1)

    def _match_locked_tracks_by_iou(
        self,
        det_boxes: List[Tuple[float, float, float, float]],
    ) -> Dict[int, Any]:
        """
        Per-detection matching against already-locked active tracks using both current and
        Kalman-predicted bounding boxes (IoU >= 0.25, strictly isolated from any other
        approaching/overlapping detection, active track, or nearby lost track, and not due
        for periodic Re-ID refresh).
        Forces live inference whenever another face is nearby so ByteTrack Re-ID swap defense
        always operates on fresh embeddings rather than stale copies.
        """
        if not det_boxes or not self.tracker.tracked_tracks:
            return {}

        matched: Dict[int, Any] = {}
        used_track_ids = set()
        for d_idx, d_box in enumerate(det_boxes):
            best_iou = 0.25
            best_trk = None
            second_iou = 0.0
            for trk in self.tracker.tracked_tracks:
                pred_box = trk.peek_predicted_bbox() if hasattr(trk, "peek_predicted_bbox") else trk.bbox
                iou = max(self._box_iou(trk.bbox, d_box), self._box_iou(pred_box, d_box))
                if self.locker.is_lock_finalized(trk.track_id) and iou >= best_iou:
                    second_iou = max(second_iou, best_iou if best_trk is not None else 0.0)
                    best_iou = iou
                    best_trk = trk
                else:
                    second_iou = max(second_iou, iou)

            if best_trk is not None and second_iou < 0.20 and best_trk.track_id not in used_track_ids:
                last_inf = self._last_infer_frame_by_track.get(best_trk.track_id, 0)
                if (
                    self.reid_refresh_interval > 0
                    and (self._frame_counter - last_inf) >= self.reid_refresh_interval
                ):
                    continue

                pred_best = best_trk.peek_predicted_bbox() if hasattr(best_trk, "peek_predicted_bbox") else best_trk.bbox
                nearby_det = any(
                    other_idx != d_idx
                    and (
                        self._boxes_nearby(d_box, other_box)
                        or self._boxes_nearby(best_trk.bbox, other_box)
                        or self._boxes_nearby(pred_best, other_box)
                    )
                    for other_idx, other_box in enumerate(det_boxes)
                )
                if nearby_det:
                    continue

                nearby_other_track = False
                for other_trk in self.tracker.tracked_tracks:
                    if other_trk.track_id == best_trk.track_id:
                        continue
                    other_pred = (
                        other_trk.peek_predicted_bbox()
                        if hasattr(other_trk, "peek_predicted_bbox")
                        else other_trk.bbox
                    )
                    if (
                        self._boxes_nearby(d_box, other_trk.bbox)
                        or self._boxes_nearby(best_trk.bbox, other_trk.bbox)
                        or self._boxes_nearby(d_box, other_pred)
                        or self._boxes_nearby(pred_best, other_pred)
                    ):
                        nearby_other_track = True
                        break
                if nearby_other_track:
                    continue

                nearby_lost_track = False
                for lost_t in self.tracker.lost_tracks:
                    lost_pred = (
                        lost_t.peek_predicted_bbox()
                        if hasattr(lost_t, "peek_predicted_bbox")
                        else lost_t.bbox
                    )
                    if (
                        self._boxes_nearby(d_box, lost_t.bbox)
                        or self._boxes_nearby(best_trk.bbox, lost_t.bbox)
                        or self._boxes_nearby(d_box, lost_pred)
                        or self._boxes_nearby(pred_best, lost_pred)
                    ):
                        nearby_lost_track = True
                        break
                if nearby_lost_track:
                    continue

                matched[d_idx] = best_trk
                used_track_ids.add(best_trk.track_id)
        return matched

    def process_frame(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Processes a single video frame locally across multiple targets and lighting environments.
        Acquires an immediate 1-shot lock on new targets and skips redundant neural inference
        on strictly isolated locked targets (with periodic Re-ID refresh and proximity-triggered
        live Re-ID inference to prevent identity swaps).
        """
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return []
        self._frame_counter += 1
        H, W = frame.shape[:2]
        frame_ts = time.perf_counter()
        raw_dets = self.detect_faces(frame)

        locked_det_map = self._match_locked_tracks_by_iou([d["bbox"] for d in raw_dets])

        crops: List[np.ndarray] = []
        valid_det_indices: List[int] = []
        env_unc_multipliers: List[float] = []

        for i, d in enumerate(raw_dets):
            if i in locked_det_map:
                continue
            if float(d.get("score", 0.9)) < self.tracker.track_thresh:
                continue
            crop_rgb = None
            lmks = d.get("landmarks")
            if lmks is not None:
                try:
                    lmks_arr = np.asarray(lmks, dtype=np.float32)
                    if lmks_arr.shape == (5, 2) and np.all(np.isfinite(lmks_arr)):
                        # Apply per-track One-Euro low-pass filter to remove sub-pixel detector jitter
                        best_trk_id = None
                        best_trk_iou = 0.30
                        d_box = d["bbox"]
                        for trk in self.tracker.tracked_tracks:
                            pred_b = trk.peek_predicted_bbox() if hasattr(trk, "peek_predicted_bbox") else trk.bbox
                            iou_t = max(self._box_iou(trk.bbox, d_box), self._box_iou(pred_b, d_box))
                            if iou_t >= best_trk_iou:
                                best_trk_iou = iou_t
                                best_trk_id = trk.track_id
                        if best_trk_id is not None:
                            flt = self._landmark_filters.get(best_trk_id)
                            if flt is None:
                                flt = OneEuroLandmarkFilter()
                                self._landmark_filters[best_trk_id] = flt
                            lmks_arr = flt.filter(lmks_arr, timestamp=frame_ts)
                        aligned_bgr = self.aligner.align(frame, lmks_arr)
                        crop_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
                except Exception:
                    crop_rgb = None

            if crop_rgb is None:
                x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(W, x2)
                y2 = min(H, y2)
                if x2 > x1 and y2 > y1:
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        crop_resized = cv2.resize(crop, (self.target_size, self.target_size))
                        crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)

            if crop_rgb is not None:
                if self.enable_env_normalization:
                    crop_rgb, env_info = self.env_normalizer.normalize_crop_for_inference(crop_rgb, is_bgr=False)
                    env_unc_multipliers.append(float(env_info.get("uncertainty_multiplier", 1.0)))
                else:
                    env_unc_multipliers.append(1.0)
                crops.append(crop_rgb)
                valid_det_indices.append(i)

        age_preds, std_preds, gender_logits, reid_feats = self._infer_crops(crops)

        # Build tracker detections, linking det_id to crop index
        crop_index_by_det: Dict[int, int] = {}
        for crop_idx, det_i in enumerate(valid_det_indices):
            crop_index_by_det[det_i] = crop_idx

        tracker_dets: List[Detection] = []
        for det_i, d in enumerate(raw_dets):
            rf = None
            if det_i in crop_index_by_det:
                c_idx = crop_index_by_det[det_i]
                rf = reid_feats[c_idx] if c_idx < len(reid_feats) else None
            # Never copy stale track.reid_feat onto skipped detections: pass reid_feat=None on
            # strictly isolated skipped frames so ByteTrack Re-ID swap defense is never blinded.
            tracker_dets.append(Detection(
                bbox=d["bbox"],
                score=d["score"],
                reid_feat=rf,
                det_id=det_i,
            ))

        online_tracks = self.tracker.update(tracker_dets)
        retain_ids = [t.track_id for t in online_tracks] + [t.track_id for t in self.tracker.lost_tracks]
        self.locker.prune_inactive(retain_ids)
        retain_set = set(retain_ids)
        for stale_tid in [tid for tid in self._landmark_filters if tid not in retain_set]:
            self._landmark_filters.pop(stale_tid, None)
        for stale_tid in [tid for tid in self._last_infer_frame_by_track if tid not in retain_set]:
            self._last_infer_frame_by_track.pop(stale_tid, None)
        for lost_t in self.tracker.lost_tracks:
            self.locker.coast(lost_t.track_id)

        used_crop_indices = set()
        output_targets: List[Dict[str, Any]] = []
        for t in online_tracks:
            matched_crop_idx = None
            matched_det_idx: Optional[int] = None
            if t.last_det_id is not None:
                matched_det_idx = t.last_det_id
                if t.last_det_id in crop_index_by_det:
                    matched_crop_idx = crop_index_by_det[t.last_det_id]
                    used_crop_indices.add(matched_crop_idx)
            else:
                # Strict 1-to-1 Spatial IoU fallback ONLY when tracker did not link a specific det_id
                best_iou = 0.2
                best_idx = None
                for det_i in valid_det_indices:
                    cand_c_idx = crop_index_by_det.get(det_i)
                    if cand_c_idx is None or cand_c_idx in used_crop_indices:
                        continue
                    d_box = raw_dets[det_i]["bbox"]
                    xx1 = max(t.bbox[0], d_box[0])
                    yy1 = max(t.bbox[1], d_box[1])
                    xx2 = min(t.bbox[2], d_box[2])
                    yy2 = min(t.bbox[3], d_box[3])
                    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                    area_t = max(0.0, t.bbox[2] - t.bbox[0]) * max(0.0, t.bbox[3] - t.bbox[1])
                    area_d = max(0.0, d_box[2] - d_box[0]) * max(0.0, d_box[3] - d_box[1])
                    iou = inter / (area_t + area_d - inter + 1e-8)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = det_i
                if best_idx is not None and best_idx in crop_index_by_det:
                    matched_crop_idx = crop_index_by_det[best_idx]
                    matched_det_idx = best_idx
                    used_crop_indices.add(matched_crop_idx)

            age_int_probs_list = getattr(self, "_last_interval_probs", None)
            iv_probs_val: Optional[np.ndarray] = None
            if matched_crop_idx is not None and matched_crop_idx < len(age_preds):
                age_val = float(age_preds[matched_crop_idx])
                std_val = float(std_preds[matched_crop_idx])
                g_logit = float(gender_logits[matched_crop_idx])
                if isinstance(age_int_probs_list, list) and matched_crop_idx < len(age_int_probs_list):
                    iv_probs_val = age_int_probs_list[matched_crop_idx]
                has_meas = True
                self._last_infer_frame_by_track[t.track_id] = self._frame_counter
            else:
                age_val = 25.0
                std_val = float(self.locker._initial_stds.get(t.track_id, 1.0))
                g_logit = 0.0
                has_meas = False

            yaw_val, pitch_val = 0.0, 0.0
            det_i_for_pose = (
                t.last_det_id
                if (t.last_det_id is not None and 0 <= t.last_det_id < len(raw_dets))
                else matched_det_idx
            )
            if det_i_for_pose is not None and 0 <= det_i_for_pose < len(raw_dets):
                lmks_pose = raw_dets[det_i_for_pose].get("landmarks")
                if lmks_pose is not None:
                    yaw_val, pitch_val = estimate_head_pose_from_landmarks(lmks_pose)

            lock_info = self.locker.update(
                track_id=t.track_id,
                age_pred=age_val,
                aleatoric_std=std_val,
                gender_logit=g_logit,
                yaw=yaw_val,
                pitch=pitch_val,
                age_interval_probs=iv_probs_val,
                has_measurement=has_meas,
            )

            output_targets.append({
                "track_id": t.track_id,
                "bbox": t.bbox,
                "score": t.score,
                "locked_age": lock_info["locked_age"],
                "locked_age_interval": lock_info["locked_age_interval"],
                "locked_age_interval_idx": lock_info["locked_age_interval_idx"],
                "locked_gender": lock_info["locked_gender"],
                "gender_prob": lock_info["gender_prob"],
                "aleatoric_std": std_val,
            })

        return output_targets
