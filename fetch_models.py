"""
SHA-256-Verified Production Model Fetcher
=========================================
Downloads and cryptographically verifies the three pinned production artifacts
from GitHub Releases (`v2.0.0-models`, zero authentication required):
  1. `models/scrfd_10g.onnx`                     (16.9 MB)
  2. `models/chronos_v2_flagship.onnx`           (387.3 MB)
  3. `models/chronos_v2_flagship_calibration.json` (38.1 KB)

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
import ipaddress
import os
import shutil
import socket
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
    check_no_symlinks_in_ancestors,
    is_symlink_or_junction,
    validate_safe_file_path,
    verify_artifact_file,
)

ALLOWED_HTTPS_HOSTS = frozenset({"github.com", "huggingface.co"})
KAGGLE_TIMEOUT_SECONDS: int = 600
_NAT64_WELL_KNOWN_NET = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL_NET = ipaddress.ip_network("64:ff9b:1::/48")


def _parse_ip_or_none(ip_str: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    cleaned = ip_str.split("%", 1)[0].strip("[]")
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        pass
    # Catch BSD/POSIX shorthand, decimal, hex, and octal IPv4 forms (e.g. 127.1, 2130706433, 0x7f000001, 0177.0.0.1)
    try:
        return ipaddress.IPv4Address(socket.inet_aton(cleaned))
    except OSError:
        return None


def _is_non_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None and _is_non_public_ip(ip.ipv4_mapped):
            return True
        if ip.sixtofour is not None and _is_non_public_ip(ip.sixtofour):
            return True
        if ip.teredo is not None:
            server_ip, client_ip = ip.teredo
            if _is_non_public_ip(server_ip) or _is_non_public_ip(client_ip):
                return True
        if ip in _NAT64_WELL_KNOWN_NET or ip in _NAT64_LOCAL_NET:
            embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            if _is_non_public_ip(embedded_v4):
                return True
    return bool(
        (not ip.is_global)
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_https_target_url(url: str) -> None:
    """Enforces HTTPS scheme and blocks redirects/targets pointing to loopback, private, link-local, or non-global IPs."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ModelIntegrityError(f"Refusing non-HTTPS redirect target: {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ModelIntegrityError(f"Refusing redirect target with embedded credentials: {url!r}")
    try:
        port = parsed.port or 443
    except ValueError as exc:
        raise ModelIntegrityError(f"Refusing redirect target with invalid port: {url!r}") from exc
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ModelIntegrityError(f"Refusing redirect target without hostname: {url!r}")
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        raise ModelIntegrityError(f"Refusing redirect to local/loopback host: {url!r}")

    literal_ip = _parse_ip_or_none(host)
    if literal_ip is not None:
        if _is_non_public_ip(literal_ip):
            raise ModelIntegrityError(f"Refusing redirect to private/loopback/link-local IP: {url!r}")
        return

    # For DNS hostnames, verify resolved addresses do not point to private/loopback/link-local/non-global IPs
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            resolved_ip = _parse_ip_or_none(str(sockaddr[0]))
            if resolved_ip is not None and _is_non_public_ip(resolved_ip):
                raise ModelIntegrityError(
                    f"Refusing redirect host {host!r} resolving to private/loopback/link-local IP {str(resolved_ip)!r}"
                )


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Rejects any HTTP 3xx redirect that downgrades away from HTTPS or targets non-public IPs."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        _validate_https_target_url(target)
        return super().redirect_request(req, fp, code, msg, headers, target)


def _ensure_safe_models_dir(models_dir: Path, *, create: bool = True) -> Path:
    check_no_symlinks_in_ancestors(models_dir, context="models directory")
    if models_dir.exists():
        if not models_dir.is_dir():
            raise ModelIntegrityError(f"Models path exists and is not a directory: {models_dir}")
        return models_dir.resolve()
    if not create:
        return models_dir if models_dir.is_absolute() else Path(os.path.abspath(os.fspath(models_dir)))
    models_dir.mkdir(parents=True, exist_ok=True)
    check_no_symlinks_in_ancestors(models_dir, context="models directory")
    return models_dir.resolve()


def _download_https_verified(spec: ModelArtifactSpec, dest: Path) -> None:
    if not spec.url:
        raise ValueError(f"Artifact {spec.key!r} is missing an HTTPS URL.")
    parsed = urllib.parse.urlparse(spec.url)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in ALLOWED_HTTPS_HOSTS:
        raise ModelIntegrityError(f"Refusing download from unpinned URL: {spec.url!r}")
    _validate_https_target_url(spec.url)

    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    tmp_path: Optional[Path] = None
    try:
        req = urllib.request.Request(spec.url, headers={"User-Agent": "chronos-v2-fetch/1.0"})
        hasher = hashlib.sha256()
        written = 0
        with opener.open(req, timeout=120) as resp:
            _validate_https_target_url(resp.geturl())
            cl_header = resp.headers.get("Content-Length") if getattr(resp, "headers", None) is not None else None
            if cl_header is not None:
                try:
                    declared_len = int(str(cl_header).strip())
                except ValueError as exc:
                    raise ModelIntegrityError(
                        f"Invalid Content-Length header {cl_header!r} for {spec.filename}."
                    ) from exc
                if declared_len != spec.size_bytes:
                    raise ModelIntegrityError(
                        f"Content-Length mismatch for {spec.filename}: "
                        f"expected {spec.size_bytes:,} B, got {declared_len:,} B."
                    )

            next_progress_bytes = 50 * 1024 * 1024
            show_progress = spec.size_bytes >= next_progress_bytes
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{dest.name}.tmp.",
                dir=str(dest.parent),
                delete=False,
            ) as out:
                tmp_path = Path(out.name)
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
                    if show_progress and written >= next_progress_bytes and written < spec.size_bytes:
                        pct = (written / float(spec.size_bytes)) * 100.0
                        print(f"          {spec.filename}: {written / (1024 * 1024):.1f} MiB ({pct:.0f}%)")
                        next_progress_bytes += 50 * 1024 * 1024

        digest = hasher.hexdigest().lower()
        if written != spec.size_bytes:
            raise ModelIntegrityError(
                f"Downloaded size mismatch for {spec.filename}: expected {spec.size_bytes:,} B, got {written:,} B."
            )
        if not hmac.compare_digest(digest, spec.sha256.lower()):
            raise ModelIntegrityError(
                f"Downloaded SHA-256 mismatch for {spec.filename}: expected {spec.sha256}, got {digest}."
            )
        if tmp_path is None:
            raise ModelIntegrityError(f"Temporary staging file was not created for {spec.filename}.")
        os.replace(tmp_path, dest)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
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

    # mkdtemp creates an unpredictable 0700 staging directory inside dest.parent (same filesystem for atomic replace)
    stage_dir = Path(tempfile.mkdtemp(prefix=".fetch_stage_", dir=str(dest.parent)))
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
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=KAGGLE_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Kaggle download timed out after {KAGGLE_TIMEOUT_SECONDS}s for "
                f"{spec.kaggle_dataset}/{spec.kaggle_filename}."
            ) from exc
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(
                f"Kaggle download failed for {spec.kaggle_dataset}/{spec.kaggle_filename} "
                f"(exit {proc.returncode}): {err_msg}"
            )

        direct_file = stage_dir / spec.kaggle_filename
        zipped_file = stage_dir / f"{spec.kaggle_filename}.zip"

        if direct_file.is_file() and not is_symlink_or_junction(direct_file):
            staged_candidate = direct_file
        elif zipped_file.is_file() and not is_symlink_or_junction(zipped_file):
            staged_candidate = stage_dir / f".extracted_{spec.filename}"
            _extract_single_zip_member(
                zipped_file,
                spec.kaggle_filename,
                staged_candidate,
                max_bytes=spec.size_bytes,
            )
        else:
            found = [p.name for p in stage_dir.iterdir()]
            raise ModelIntegrityError(
                f"Expected Kaggle output {spec.kaggle_filename!r} not found in staging dir; saw {found}."
            )

        # Verify exact size + SHA-256 strictly INSIDE 0700 stage_dir before atomic os.replace()
        verified_staged = verify_artifact_file(
            staged_candidate,
            expected_sha256=spec.sha256,
            expected_size=spec.size_bytes,
            allowed_root=stage_dir,
        )
        os.replace(verified_staged, dest)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def fetch_artifacts(
    keys: Iterable[str],
    models_dir: Path = DEFAULT_MODELS_DIR,
    verify_only: bool = False,
    force: bool = False,
    kaggle_config_dir: Optional[Path] = None,
) -> int:
    try:
        safe_root = _ensure_safe_models_dir(models_dir, create=not verify_only)
    except (ModelIntegrityError, OSError) as exc:
        print(f"[FAIL]    models-dir: {exc}", file=sys.stderr)
        return 1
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

        use_kaggle = kaggle_config_dir is not None and bool(spec.kaggle_dataset)
        active_source = "kaggle" if use_kaggle else spec.source_type
        print(f"[FETCH]   {spec.filename} ({spec.size_bytes:,} B) from {active_source}...")
        try:
            if active_source == "https":
                _download_https_verified(spec, dest)
            elif active_source == "kaggle":
                _download_kaggle_verified(spec, dest, kaggle_config_dir=kaggle_config_dir)
            else:
                raise ValueError(f"Unsupported source_type: {active_source!r}")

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
