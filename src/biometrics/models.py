"""
Pinned Production Model Registry & Fail-Closed SHA-256 Verification
===================================================================
Defines cryptographic hashes, byte sizes, and canonical filenames for the
three Torch-free production artifacts:
  1. `models/scrfd_10g.onnx`                     (InsightFace SCRFD-10G detector)
  2. `models/chronos_v2_flagship.onnx`           (CHRONOS-HybridNet V2 Flagship p4)
  3. `models/chronos_v2_flagship_calibration.json` (Stage-3 conformal calibration)

All path lookups reject symlinks, path-traversal escapes, size mismatches,
and SHA-256 digest mismatches (fail-closed).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


class ModelMissingError(FileNotFoundError):
    """Raised when a required production model artifact is not present locally."""


class ModelIntegrityError(ValueError):
    """Raised when a model artifact fails path-safety, size, or SHA-256 verification."""


@dataclass(frozen=True)
class ModelArtifactSpec:
    """Cryptographically pinned specification for a production model artifact."""

    key: str
    filename: str
    size_bytes: int
    sha256: str
    source_type: str  # "https" or "kaggle"
    url: Optional[str] = None
    kaggle_dataset: Optional[str] = None
    kaggle_filename: Optional[str] = None
    license_note: str = ""


REPO_ROOT: Path = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELS_DIR: Path = REPO_ROOT / "models"

MODEL_REGISTRY: Dict[str, ModelArtifactSpec] = {
    "scrfd_10g": ModelArtifactSpec(
        key="scrfd_10g",
        filename="scrfd_10g.onnx",
        size_bytes=16_923_827,
        sha256="5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        source_type="https",
        url=(
            "https://huggingface.co/immich-app/buffalo_l/resolve/"
            "d09715916a0778919a770c343533641e250b8699/detection/model.onnx"
        ),
        license_note="InsightFace Pretrained SCRFD-10G — Non-Commercial Research Only",
    ),
    "flagship_onnx": ModelArtifactSpec(
        key="flagship_onnx",
        filename="chronos_v2_flagship.onnx",
        size_bytes=387_283_300,
        sha256="9bb369770fd4a8ce8f1e1ef9e03cfccad4fa740351c56b13f225c46fa020066f",
        source_type="kaggle",
        kaggle_dataset="vnthanhphm/chronos-v2-flagship-final",
        kaggle_filename="chronos_v2_base_convnextv2_base_224.onnx",
        license_note="CHRONOS-HybridNet V2 Flagship (p4) — Non-Commercial Research Only",
    ),
    "flagship_calibration": ModelArtifactSpec(
        key="flagship_calibration",
        filename="chronos_v2_flagship_calibration.json",
        size_bytes=38_134,
        sha256="cb0c9214ee05c7596f621a66f00ae664f94eef0ea866052d69d76890b057742e",
        source_type="kaggle",
        kaggle_dataset="vnthanhphm/chronos-v2-flagship-final",
        kaggle_filename="calibration_and_soup_report.json",
        license_note="CHRONOS-HybridNet V2 Stage-3 Calibration & Conformal Quantiles",
    ),
}


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Streams a file in fixed-size chunks to compute its lowercase SHA-256 hex digest."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def is_symlink_or_junction(path: Path) -> bool:
    """
    Returns True if `path` is a POSIX/Windows symlink OR a Windows NTFS junction /
    mount-point reparse point (which `Path.is_symlink()` misses on Python 3.11).
    """
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
    except OSError:
        return False

    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if reparse_flag and (attrs & reparse_flag):
        reparse_tag = getattr(st, "st_reparse_tag", 0)
        symlink_tag = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
        mount_tag = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
        if reparse_tag in (symlink_tag, mount_tag):
            return True
    return False


def _walk_relative_components_no_links(base: Path, target: Path) -> None:
    """Checks `base` and every path component strictly below `base` for symlinks or NTFS junctions."""
    if is_symlink_or_junction(base):
        raise ModelIntegrityError(f"Symlink or junction directory rejected: {base}")
    rel = target.relative_to(base)
    cursor = base
    for part in rel.parts:
        cursor = cursor / part
        if is_symlink_or_junction(cursor):
            raise ModelIntegrityError(f"Symlink or junction rejected inside model root: {cursor}")


def validate_safe_file_path(
    path: str | Path,
    allowed_root: Optional[str | Path] = None,
    must_exist: bool = True,
) -> Path:
    """
    Validates that a path contains no NUL bytes, does not contain '..' traversal tokens,
    does not escape `allowed_root`, does not traverse symlinks or Windows NTFS junctions,
    and points to a regular file (never a directory or special device).
    """
    raw_str = os.fspath(path)
    if "\x00" in raw_str:
        raise ModelIntegrityError("Model path contains an illegal NUL byte.")

    candidate = Path(raw_str)
    if ".." in candidate.parts:
        raise ModelIntegrityError(f"Path traversal ('..') rejected: {candidate}")

    if allowed_root is not None:
        root_raw = Path(os.fspath(allowed_root))
        if ".." in root_raw.parts:
            raise ModelIntegrityError(f"Path traversal ('..') rejected in allowed_root: {root_raw}")
        if is_symlink_or_junction(root_raw):
            raise ModelIntegrityError(f"Model directory cannot be a symlink or junction: {root_raw}")

        # Lexically anchor root_raw without dereferencing symlinks so relative root + absolute candidate still works
        root_lexical = root_raw if root_raw.is_absolute() else Path(os.path.abspath(os.fspath(root_raw)))
        if is_symlink_or_junction(root_lexical):
            raise ModelIntegrityError(f"Model directory cannot be a symlink or junction: {root_raw}")
        root_resolved = root_raw.resolve()

        if not candidate.is_absolute():
            candidate = root_lexical / candidate

        # Walk every component below allowed_root (whether candidate matched lexical or resolved root)
        checked_rel = False
        for base in (root_raw, root_lexical, root_resolved):
            try:
                _walk_relative_components_no_links(base, candidate)
                checked_rel = True
                break
            except ValueError:
                continue
        if not checked_rel and (is_symlink_or_junction(candidate) or is_symlink_or_junction(candidate.parent)):
            raise ModelIntegrityError(f"Symlink or junction model path rejected: {candidate}")

        resolved = candidate.resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ModelIntegrityError(
                f"Path escapes allowed model root {root_resolved}: {candidate}"
            ) from exc
    else:
        if is_symlink_or_junction(candidate) or is_symlink_or_junction(candidate.parent):
            raise ModelIntegrityError(f"Symlink or junction model path rejected: {candidate}")
        resolved = candidate.resolve()

    if is_symlink_or_junction(candidate) or is_symlink_or_junction(resolved):
        raise ModelIntegrityError(f"Symlink or junction model path rejected: {candidate}")

    if resolved.exists():
        if not resolved.is_file():
            raise ModelIntegrityError(f"Model path is not a regular file: {resolved}")
    elif must_exist:
        raise ModelMissingError(
            f"Required model artifact not found: {resolved}\n"
            "Run `python fetch_models.py` to download and verify all production weights."
        )

    return resolved


def verify_artifact_file(
    path: str | Path,
    expected_sha256: str,
    expected_size: Optional[int] = None,
    allowed_root: Optional[str | Path] = None,
) -> Path:
    """
    Verifies path safety, regular-file status, optional byte length, and exact
    SHA-256 digest using constant-time comparison.
    """
    resolved = validate_safe_file_path(path, allowed_root=allowed_root, must_exist=True)

    actual_size = resolved.stat().st_size
    if expected_size is not None and actual_size != int(expected_size):
        raise ModelIntegrityError(
            f"Size mismatch for {resolved.name}: expected {expected_size:,} B, got {actual_size:,} B."
        )

    actual_sha = compute_sha256(resolved)
    target_sha = str(expected_sha256).strip().lower()
    if not hmac.compare_digest(actual_sha, target_sha):
        raise ModelIntegrityError(
            f"SHA-256 mismatch for {resolved.name}: expected {target_sha}, got {actual_sha}."
        )
    return resolved


def resolve_verified_model(
    artifact_key: str,
    model_path: Optional[str | Path] = None,
    models_dir: Optional[str | Path] = None,
    verify_sha256: bool = True,
) -> Path:
    """
    Resolves and cryptographically verifies a pinned production model artifact.

    Args:
        artifact_key: Key in `MODEL_REGISTRY` ("scrfd_10g", "flagship_onnx", "flagship_calibration").
        model_path: Optional explicit file override.
        models_dir: Optional directory containing the pinned model filenames (default: `<repo>/models`).
        verify_sha256: When True (default), enforces pinned byte size and SHA-256 digest.
    """
    if artifact_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model artifact key: {artifact_key!r}")
    spec = MODEL_REGISTRY[artifact_key]

    if model_path is None:
        base_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        target_path = base_dir / spec.filename
        allowed_root: Optional[Path] = base_dir
    else:
        target_path = Path(model_path)
        allowed_root = Path(models_dir) if models_dir is not None else None

    if verify_sha256:
        return verify_artifact_file(
            target_path,
            expected_sha256=spec.sha256,
            expected_size=spec.size_bytes,
            allowed_root=allowed_root,
        )
    return validate_safe_file_path(target_path, allowed_root=allowed_root, must_exist=True)


def verify_all_models(models_dir: Optional[str | Path] = None) -> Dict[str, Path]:
    """Verifies all three pinned production artifacts in `models_dir`."""
    verified: Dict[str, Path] = {}
    for key in MODEL_REGISTRY:
        verified[key] = resolve_verified_model(key, models_dir=models_dir, verify_sha256=True)
    return verified
