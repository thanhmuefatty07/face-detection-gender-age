"""
SHA-256-Verified Production Model Fetcher
=========================================
Downloads and cryptographically verifies the three pinned production artifacts:
  1. `models/scrfd_10g.onnx`                     (pinned HuggingFace revision)
  2. `models/chronos_v2_flagship.onnx`           (Kaggle: vnthanhphm/chronos-v2-flagship-final)
  3. `models/chronos_v2_flagship_calibration.json` (Kaggle: vnthanhphm/chronos-v2-flagship-final)

Security invariants:
  - Streams to a temporary sibling file and verifies exact byte size + SHA-256
    BEFORE atomic `os.replace()` into `models/`.
  - Rejects symlinks, path-traversal escapes, and non-HTTPS URLs.
  - Never prints, logs, or copies Kaggle credential contents.

Usage:
  python fetch_models.py                 # Fetch & verify all missing/mismatched artifacts
  python fetch_models.py --verify-only   # Verify local models without network access
  python fetch_models.py --force         # Re-download and re-verify all artifacts
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable, Optional

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.biometrics.models import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    MODEL_REGISTRY,
    ModelArtifactSpec,
    ModelIntegrityError,
    ModelMissingError,
    compute_sha256,
    is_symlink_or_junction,
    validate_safe_file_path,
    verify_artifact_file,
)

ALLOWED_HTTPS_HOSTS = frozenset({"huggingface.co"})


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Rejects any HTTP 3xx redirect that downgrades away from HTTPS."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        parsed = urllib.parse.urlparse(target)
        if parsed.scheme.lower() != "https":
            raise ModelIntegrityError(f"Refusing non-HTTPS redirect target: {target!r}")
        return super().redirect_request(req, fp, code, msg, headers, target)


def _ensure_safe_models_dir(models_dir: Path) -> Path:
    if is_symlink_or_junction(models_dir):
        raise ModelIntegrityError(f"Models directory cannot be a symlink or junction: {models_dir}")
    if models_dir.exists() and not models_dir.is_dir():
        raise ModelIntegrityError(f"Models path exists and is not a directory: {models_dir}")
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir.resolve()


def _download_https_verified(spec: ModelArtifactSpec, dest: Path) -> None:
    if not spec.url:
        raise ValueError(f"Artifact {spec.key!r} is missing an HTTPS URL.")
    parsed = urllib.parse.urlparse(spec.url)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in ALLOWED_HTTPS_HOSTS:
        raise ModelIntegrityError(f"Refusing download from unpinned URL: {spec.url!r}")

    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    tmp_path = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        req = urllib.request.Request(spec.url, headers={"User-Agent": "chronos-v2-fetch/1.0"})
        hasher = hashlib.sha256()
        written = 0
        with opener.open(req, timeout=120) as resp, open(tmp_path, "wb") as out:
            final_scheme = urllib.parse.urlparse(resp.geturl()).scheme.lower()
            if final_scheme != "https":
                raise ModelIntegrityError(f"Refusing non-HTTPS response URL: {resp.geturl()!r}")
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > spec.size_bytes:
                    raise ModelIntegrityError(
                        f"Downloaded payload for {spec.filename} exceeded pinned size "
                        f"({spec.size_bytes:,} B); aborting."
                    )
                out.write(chunk)
                hasher.update(chunk)

        digest = hasher.hexdigest().lower()
        if written != spec.size_bytes:
            raise ModelIntegrityError(
                f"Downloaded size mismatch for {spec.filename}: expected {spec.size_bytes:,} B, got {written:,} B."
            )
        if not hmac.compare_digest(digest, spec.sha256.lower()):
            raise ModelIntegrityError(
                f"Downloaded SHA-256 mismatch for {spec.filename}: expected {spec.sha256}, got {digest}."
            )
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _extract_single_zip_member(
    zip_path: Path,
    expected_name: str,
    out_path: Path,
    max_bytes: Optional[int] = None,
) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        target_member = None
        for member in members:
            if Path(member).name == expected_name:
                target_member = member
                break
        if target_member is None:
            if len(members) == 1:
                target_member = members[0]
            else:
                raise ModelIntegrityError(
                    f"Zip archive {zip_path.name} does not contain expected file {expected_name!r}."
                )
        info = zf.getinfo(target_member)
        if max_bytes is not None and info.file_size > int(max_bytes):
            raise ModelIntegrityError(
                f"Zip member {target_member!r} declared size {info.file_size:,} B exceeds limit {max_bytes:,} B."
            )
        # Stream extract directly without trusting zip member directory paths (Zip Slip & zip-bomb safe)
        written = 0
        with zf.open(target_member, "r") as src, open(out_path, "wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if max_bytes is not None and written > int(max_bytes):
                    raise ModelIntegrityError(
                        f"Zip member {target_member!r} decompressed size exceeded limit {max_bytes:,} B."
                    )
                dst.write(chunk)


def _download_kaggle_verified(
    spec: ModelArtifactSpec,
    dest: Path,
    kaggle_config_dir: Optional[Path] = None,
) -> None:
    if not spec.kaggle_dataset or not spec.kaggle_filename:
        raise ValueError(f"Artifact {spec.key!r} is missing Kaggle dataset metadata.")

    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe is None:
        raise RuntimeError(
            "Kaggle CLI (`kaggle`) is not installed. Install it via `pip install kaggle>=1.6.0` "
            "and place your API token at `~/.kaggle/kaggle.json` (or pass `--kaggle-config-dir`)."
        )

    env = os.environ.copy()
    if kaggle_config_dir is not None:
        cfg_dir = kaggle_config_dir.resolve()
        if not (cfg_dir / "kaggle.json").is_file():
            raise FileNotFoundError(f"kaggle.json not found inside --kaggle-config-dir: {cfg_dir}")
        env["KAGGLE_CONFIG_DIR"] = str(cfg_dir)

    stage_dir = Path(tempfile.mkdtemp(prefix=".fetch_stage_", dir=str(dest.parent)))
    tmp_path = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    try:
        cmd = [
            kaggle_exe,
            "datasets",
            "download",
            "-d",
            spec.kaggle_dataset,
            "-f",
            spec.kaggle_filename,
            "-p",
            str(stage_dir),
            "--force",
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"Kaggle download failed for {spec.kaggle_dataset}/{spec.kaggle_filename} "
                f"(exit {proc.returncode}): {err_msg}"
            )

        direct_file = stage_dir / spec.kaggle_filename
        zipped_file = stage_dir / f"{spec.kaggle_filename}.zip"

        if direct_file.is_file() and not is_symlink_or_junction(direct_file):
            shutil.move(str(direct_file), str(tmp_path))
        elif zipped_file.is_file() and not is_symlink_or_junction(zipped_file):
            _extract_single_zip_member(
                zipped_file,
                spec.kaggle_filename,
                tmp_path,
                max_bytes=spec.size_bytes,
            )
        else:
            found = [p.name for p in stage_dir.iterdir()]
            raise ModelIntegrityError(
                f"Expected Kaggle output {spec.kaggle_filename!r} not found in staging dir; saw {found}."
            )

        actual_size = tmp_path.stat().st_size
        if actual_size != spec.size_bytes:
            raise ModelIntegrityError(
                f"Downloaded size mismatch for {spec.filename}: expected {spec.size_bytes:,} B, got {actual_size:,} B."
            )
        actual_sha = compute_sha256(tmp_path)
        if not hmac.compare_digest(actual_sha, spec.sha256.lower()):
            raise ModelIntegrityError(
                f"Downloaded SHA-256 mismatch for {spec.filename}: expected {spec.sha256}, got {actual_sha}."
            )
        os.replace(tmp_path, dest)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        shutil.rmtree(stage_dir, ignore_errors=True)


def fetch_artifacts(
    keys: Iterable[str],
    models_dir: Path = DEFAULT_MODELS_DIR,
    verify_only: bool = False,
    force: bool = False,
    kaggle_config_dir: Optional[Path] = None,
) -> int:
    safe_root = _ensure_safe_models_dir(models_dir)
    failures = 0

    for key in keys:
        spec = MODEL_REGISTRY[key]
        try:
            dest = validate_safe_file_path(safe_root / spec.filename, allowed_root=safe_root, must_exist=False)
        except ModelIntegrityError as exc:
            print(f"[FAIL]    {spec.filename}: {exc}", file=sys.stderr)
            failures += 1
            continue

        if not force and dest.exists():
            try:
                verify_artifact_file(
                    dest,
                    expected_sha256=spec.sha256,
                    expected_size=spec.size_bytes,
                    allowed_root=safe_root,
                )
                print(f"[OK]      {spec.filename:38s} ({spec.size_bytes:>11,} B) sha256={spec.sha256[:16]}...")
                continue
            except (ModelIntegrityError, ModelMissingError) as exc:
                if verify_only:
                    print(f"[FAIL]    {spec.filename}: {exc}", file=sys.stderr)
                    failures += 1
                    continue
                print(f"[REFETCH] {spec.filename}: local artifact invalid ({exc}); re-downloading...")

        if verify_only:
            print(f"[MISSING] {spec.filename}: expected at {dest}", file=sys.stderr)
            failures += 1
            continue

        print(f"[FETCH]   {spec.filename} ({spec.size_bytes:,} B) from {spec.source_type}...")
        try:
            if spec.source_type == "https":
                _download_https_verified(spec, dest)
            elif spec.source_type == "kaggle":
                _download_kaggle_verified(spec, dest, kaggle_config_dir=kaggle_config_dir)
            else:
                raise ValueError(f"Unsupported source_type: {spec.source_type!r}")

            verify_artifact_file(
                dest,
                expected_sha256=spec.sha256,
                expected_size=spec.size_bytes,
                allowed_root=safe_root,
            )
            print(f"[VERIFIED]{spec.filename:38s} ({spec.size_bytes:>11,} B) sha256={spec.sha256[:16]}...")
        except Exception as exc:
            print(f"[ERROR]   {spec.filename}: {exc}", file=sys.stderr)
            failures += 1

    if failures > 0:
        if verify_only:
            print(
                "\nModel verification failed. Run `python fetch_models.py` to download verified artifacts.",
                file=sys.stderr,
            )
        return 1
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and SHA-256-verify CHRONOS-HybridNet V2 Flagship & SCRFD-10G production models."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help=f"Target models directory (default: {DEFAULT_MODELS_DIR})",
    )
    parser.add_argument(
        "--only",
        choices=["all", *MODEL_REGISTRY.keys()],
        default="all",
        help="Fetch or verify a single artifact or all artifacts (default: all)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing local files without downloading anything (fail-closed).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download artifacts even if already present and verified.",
    )
    parser.add_argument(
        "--kaggle-config-dir",
        type=Path,
        default=None,
        help="Optional directory containing kaggle.json (defaults to KAGGLE_CONFIG_DIR or ~/.kaggle).",
    )
    args = parser.parse_args(argv)

    keys = list(MODEL_REGISTRY.keys()) if args.only == "all" else [args.only]
    return fetch_artifacts(
        keys=keys,
        models_dir=args.models_dir,
        verify_only=bool(args.verify_only),
        force=bool(args.force),
        kaggle_config_dir=args.kaggle_config_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
