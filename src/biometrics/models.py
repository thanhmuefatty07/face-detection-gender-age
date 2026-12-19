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
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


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
GITHUB_RELEASE_TAG: str = "v2.0.0-models"
GITHUB_RELEASE_BASE_URL: str = (
    f"https://github.com/thanhmuefatty07/face-detection-gender-age/releases/download/{GITHUB_RELEASE_TAG}"
)

MODEL_REGISTRY: Dict[str, ModelArtifactSpec] = {
    "scrfd_10g": ModelArtifactSpec(
        key="scrfd_10g",
        filename="scrfd_10g.onnx",
        size_bytes=16_923_827,
        sha256="5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        source_type="https",
        url=f"{GITHUB_RELEASE_BASE_URL}/scrfd_10g.onnx",
        license_note="InsightFace Pretrained SCRFD-10G — Non-Commercial Research Only",
    ),
    "flagship_onnx": ModelArtifactSpec(
        key="flagship_onnx",
        filename="chronos_v2_flagship.onnx",
        size_bytes=387_283_300,
        sha256="9bb369770fd4a8ce8f1e1ef9e03cfccad4fa740351c56b13f225c46fa020066f",
        source_type="https",
        url=f"{GITHUB_RELEASE_BASE_URL}/chronos_v2_flagship.onnx",
        kaggle_dataset="vnthanhphm/chronos-v2-flagship-final",
        kaggle_filename="chronos_v2_base_convnextv2_base_224.onnx",
        license_note="CHRONOS-HybridNet V2 Flagship (p4) — Non-Commercial Research Only",
    ),
    "flagship_calibration": ModelArtifactSpec(
        key="flagship_calibration",
        filename="chronos_v2_flagship_calibration.json",
        size_bytes=38_134,
        sha256="cb0c9214ee05c7596f621a66f00ae664f94eef0ea866052d69d76890b057742e",
        source_type="https",
        url=f"{GITHUB_RELEASE_BASE_URL}/chronos_v2_flagship_calibration.json",
        kaggle_dataset="vnthanhphm/chronos-v2-flagship-final",
        kaggle_filename="calibration_and_soup_report.json",
        license_note="CHRONOS-HybridNet V2 Stage-3 Calibration & Conformal Quantiles",
    ),
}


_MACOS_SYSTEM_ROOT_SYMLINKS = frozenset(
    {
        "/var",
        "/tmp",
        "/etc",
        "/private/var",
        "/private/tmp",
        "/private/etc",
    }
)


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Streams a file in fixed-size chunks to compute its lowercase SHA-256 hex digest."""
    _, digest = _stat_and_hash_file(path, expected_size=None, chunk_size=chunk_size)
    return digest


def _stat_and_hash_file(
    path: Path,
    expected_size: Optional[int] = None,
    chunk_size: int = 1024 * 1024,
) -> Tuple[int, str]:
    """
    Opens `path` ONCE, verifies via `os.fstat` that the open handle is a regular file,
    optionally fast-fails on size mismatch, and computes its SHA-256 digest and exact
    byte count from the same open file descriptor (zero stat/open TOCTOU).
    """
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        st = os.fstat(handle.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ModelIntegrityError(f"Model path is not a regular file: {path}")
        if expected_size is not None and st.st_size != int(expected_size):
            raise ModelIntegrityError(
                f"Size mismatch for {path.name}: expected {int(expected_size):,} B, got {st.st_size:,} B."
            )
        total_read = 0
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            total_read += len(chunk)
            if expected_size is not None and total_read > int(expected_size):
                raise ModelIntegrityError(
                    f"Size mismatch for {path.name}: file grew beyond expected {int(expected_size):,} B during read."
                )
            hasher.update(chunk)
    if expected_size is not None and total_read != int(expected_size):
        raise ModelIntegrityError(
            f"Size mismatch for {path.name}: expected {int(expected_size):,} B, read {total_read:,} B."
        )
    return total_read, hasher.hexdigest().lower()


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


def _is_exempt_macos_system_link(path: Path) -> bool:
    """Exempts ONLY macOS root system mount links (/var, /tmp, /etc and /private/*), never user subdirs."""
    if sys.platform != "darwin":
        return False
    return path.as_posix() in _MACOS_SYSTEM_ROOT_SYMLINKS


def check_no_symlinks_in_ancestors(path: Path, context: str = "model path") -> None:
    """
    Lexically anchors `path` without dereferencing links and rejects any symlink or
    Windows NTFS junction at `path` or ANY of its ancestor directories.
    """
    raw_str = os.fspath(path)
    if "\x00" in raw_str:
        raise ModelIntegrityError(f"Illegal NUL byte in {context}.")
    if ".." in Path(raw_str).parts:
        raise ModelIntegrityError(f"Path traversal ('..') rejected in {context}: {path}")

    lexical = path if path.is_absolute() else Path(os.path.abspath(raw_str))
    parts = lexical.parts
    if not parts:
        return
    cursor = Path(parts[0])
    for part in parts[1:]:
        cursor = cursor / part
        if _is_exempt_macos_system_link(cursor):
            continue
        if is_symlink_or_junction(cursor):
            raise ModelIntegrityError(f"Symlink or junction rejected in {context}: {cursor}")


def prepare_safe_ov_cache_dir(models_dir: Path, subdir_name: str) -> Optional[Path]:
    """
    Safely prepares `<models_dir>/.ov_cache/<subdir_name>` for OpenVINO disk caching.
    Returns `None` (disabling cache cleanly) if `models_dir`, any ancestor directory,
    or any cache directory component is a symlink/junction, contains traversal tokens,
    or if the filesystem is read-only / unwritable.
    """
    cache_root = models_dir / ".ov_cache"
    cache_dir = cache_root / subdir_name
    try:
        check_no_symlinks_in_ancestors(cache_dir, context="OpenVINO cache directory")
        cache_dir.mkdir(parents=True, exist_ok=True)
        check_no_symlinks_in_ancestors(cache_dir, context="OpenVINO cache directory")
        if not cache_dir.is_dir():
            return None
        return cache_dir
    except (OSError, ModelIntegrityError):
        return None


def validate_safe_file_path(
    path: str | Path,
    allowed_root: Optional[str | Path] = None,
    must_exist: bool = True,
) -> Path:
    """
    Validates that a path (and optional `allowed_root`) contains no NUL bytes, does not
    contain '..' traversal tokens, does not escape `allowed_root`, does not traverse
    symlinks or Windows NTFS junctions at ANY ancestor depth, and points to a regular file.
    """
    raw_str = os.fspath(path)
    if "\x00" in raw_str:
        raise ModelIntegrityError("Model path contains an illegal NUL byte.")

    candidate = Path(raw_str)
    if ".." in candidate.parts:
        raise ModelIntegrityError(f"Path traversal ('..') rejected: {candidate}")

    if allowed_root is not None:
        root_raw_str = os.fspath(allowed_root)
        if "\x00" in root_raw_str:
            raise ModelIntegrityError("Model allowed_root contains an illegal NUL byte.")
        root_raw = Path(root_raw_str)
        if ".." in root_raw.parts:
            raise ModelIntegrityError(f"Path traversal ('..') rejected in allowed_root: {root_raw}")

        # Lexically anchor root_raw without dereferencing symlinks and check EVERY ancestor
        root_lexical = root_raw if root_raw.is_absolute() else Path(os.path.abspath(root_raw_str))
        check_no_symlinks_in_ancestors(root_lexical, context="model directory")
        root_resolved = root_lexical.resolve()

        if not candidate.is_absolute():
            candidate = root_lexical / candidate

        # Check EVERY ancestor component of candidate (kills BYPASS A & BYPASS B)
        check_no_symlinks_in_ancestors(candidate, context="model path")

        resolved = candidate.resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ModelIntegrityError(
                f"Path escapes allowed model root {root_resolved}: {candidate}"
            ) from exc
    else:
        # Check EVERY ancestor component of candidate even when allowed_root is None (kills BYPASS A)
        check_no_symlinks_in_ancestors(candidate, context="model path")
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
    SHA-256 digest on a single file handle using constant-time comparison.
    """
    resolved = validate_safe_file_path(path, allowed_root=allowed_root, must_exist=True)
    _, actual_sha = _stat_and_hash_file(resolved, expected_size=expected_size)
    target_sha = str(expected_sha256).strip().lower()
    if not hmac.compare_digest(actual_sha, target_sha):
        raise ModelIntegrityError(
            f"SHA-256 mismatch for {resolved.name}: expected {target_sha}, got {actual_sha}."
        )
    return resolved


def read_verified_artifact_bytes(
    artifact_key: str,
    model_path: Optional[str | Path] = None,
    models_dir: Optional[str | Path] = None,
    verify_sha256: bool = True,
    max_bytes: int = 16 * 1024 * 1024,
) -> Tuple[Path, bytes]:
    """
    Reads and verifies a small artifact (e.g. calibration JSON) from a SINGLE open file
    handle, eliminating TOCTOU races between SHA-256 verification and content parsing.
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

    resolved = validate_safe_file_path(target_path, allowed_root=allowed_root, must_exist=True)
    cap = spec.size_bytes if verify_sha256 else int(max_bytes)

    with open(resolved, "rb") as handle:
        st = os.fstat(handle.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ModelIntegrityError(f"Model path is not a regular file: {resolved}")
        if verify_sha256 and st.st_size != spec.size_bytes:
            raise ModelIntegrityError(
                f"Size mismatch for {resolved.name}: expected {spec.size_bytes:,} B, got {st.st_size:,} B."
            )
        if st.st_size > cap:
            raise ModelIntegrityError(
                f"Artifact {resolved.name} size ({st.st_size:,} B) exceeds maximum read limit ({cap:,} B)."
            )
        data = handle.read(cap + 1)

    if len(data) > cap:
        raise ModelIntegrityError(
            f"Artifact {resolved.name} grew beyond read limit ({cap:,} B) during read."
        )
    if verify_sha256:
        if len(data) != spec.size_bytes:
            raise ModelIntegrityError(
                f"Size mismatch for {resolved.name}: expected {spec.size_bytes:,} B, read {len(data):,} B."
            )
        actual_sha = hashlib.sha256(data).hexdigest().lower()
        target_sha = spec.sha256.strip().lower()
        if not hmac.compare_digest(actual_sha, target_sha):
            raise ModelIntegrityError(
                f"SHA-256 mismatch for {resolved.name}: expected {target_sha}, got {actual_sha}."
            )
    return resolved, data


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
