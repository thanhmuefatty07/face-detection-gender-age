"""
Security, Supply-Chain & Torch-Free Hardening Tests
===================================================
Verifies:
  1. ZERO `torch` or `timm` imports anywhere in `sys.modules` after full package import.
  2. SHA-256 tamper & size-mismatch fail-closed rejection across all 3 pinned models.
  3. Path traversal (`..`), NUL byte, and symlink rejection in `models.py`.
  4. Static repository hygiene audit: zero `import torch`, `weights_only=False`,
     `pickle.load`, `shell=True`, unverified GitHub raw model downloads, or credential files.
"""

from __future__ import annotations

import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import pytest

import fetch_models
import src.biometrics  # noqa: F401
from src.biometrics.models import (
    MODEL_REGISTRY,
    ModelIntegrityError,
    ModelMissingError,
    compute_sha256,
    is_symlink_or_junction,
    resolve_verified_model,
    validate_safe_file_path,
    verify_artifact_file,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_zero_torch_or_timm_imports_in_runtime() -> None:
    assert "torch" not in sys.modules, "PyTorch must NEVER be imported in the Torch-free runtime!"
    assert "timm" not in sys.modules, "timm must NEVER be imported in the Torch-free runtime!"
    assert "scipy" not in sys.modules, "scipy is not a runtime dependency and must not be imported!"


def test_sha256_tamper_and_size_mismatch_rejected(tmp_path: Path) -> None:
    good = tmp_path / "artifact.bin"
    payload = b"chronos-v2-verified-bytes"
    good.write_bytes(payload)
    digest = compute_sha256(good)

    # Exact match succeeds
    assert verify_artifact_file(good, expected_sha256=digest, expected_size=len(payload), allowed_root=tmp_path) == good.resolve()

    # Wrong size fails closed
    with pytest.raises(ModelIntegrityError, match="Size mismatch"):
        verify_artifact_file(good, expected_sha256=digest, expected_size=len(payload) + 1, allowed_root=tmp_path)

    # Flip 1 byte (same size!) -> SHA-256 mismatch fails closed
    tampered = bytearray(payload)
    tampered[-1] ^= 0x01
    good.write_bytes(bytes(tampered))
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch"):
        verify_artifact_file(good, expected_sha256=digest, expected_size=len(payload), allowed_root=tmp_path)

    # Missing file -> ModelMissingError
    with pytest.raises(ModelMissingError):
        resolve_verified_model("scrfd_10g", models_dir=tmp_path, verify_sha256=True)


def test_path_traversal_nul_and_symlink_rejected(tmp_path: Path, monkeypatch) -> None:
    sub = tmp_path / "models"
    sub.mkdir()
    outside = tmp_path / "secret.onnx"
    outside.write_bytes(b"secret")

    # Path traversal outside allowed_root rejected
    with pytest.raises(ModelIntegrityError):
        validate_safe_file_path(sub / ".." / "secret.onnx", allowed_root=sub, must_exist=True)

    # Raw traversal without allowed_root rejected
    with pytest.raises(ModelIntegrityError):
        validate_safe_file_path(Path("models/../secret.onnx"), allowed_root=None, must_exist=False)

    # NUL byte rejected
    with pytest.raises(ModelIntegrityError):
        validate_safe_file_path("models/scrfd_10g.onnx\x00.txt", allowed_root=sub, must_exist=False)

    # Symlink rejected (deterministic check via real symlink if permitted, else monkeypatched is_symlink)
    target_file = sub / "scrfd_10g.onnx"
    target_file.write_bytes(b"abc")
    link_path = sub / "link.onnx"
    created_real_symlink = False
    try:
        link_path.symlink_to(target_file)
        created_real_symlink = True
    except OSError:
        created_real_symlink = False

    if created_real_symlink:
        with pytest.raises(ModelIntegrityError, match="Symlink"):
            validate_safe_file_path(link_path, allowed_root=sub, must_exist=True)
    else:
        orig_is_symlink = Path.is_symlink

        def _fake_is_symlink(self: Path) -> bool:
            if self.name == "scrfd_10g.onnx":
                return True
            return orig_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
        with pytest.raises(ModelIntegrityError, match="Symlink"):
            validate_safe_file_path(target_file, allowed_root=sub, must_exist=True)


def test_pinned_model_registry_uses_https_or_kaggle_only() -> None:
    assert set(MODEL_REGISTRY.keys()) == {"scrfd_10g", "flagship_onnx", "flagship_calibration"}
    for spec in MODEL_REGISTRY.values():
        assert len(spec.sha256) == 64
        assert re.fullmatch(r"[0-9a-f]{64}", spec.sha256)
        assert spec.size_bytes > 0
        if spec.source_type == "https":
            assert spec.url is not None and spec.url.startswith("https://huggingface.co/")


def test_repo_static_security_and_hygiene_audit() -> None:
    code_files = (
        list((REPO_ROOT / "src").rglob("*.py"))
        + [
            REPO_ROOT / "run_client.py",
            REPO_ROOT / "fetch_models.py",
            REPO_ROOT / "run.bat",
            REPO_ROOT / "run.command",
            REPO_ROOT / "run.sh",
        ]
    )
    forbidden_patterns = [
        (r"\bimport\s+torch\b", "PyTorch import found in runtime code"),
        (r"\bfrom\s+torch\b", "PyTorch import found in runtime code"),
        (r"weights_only\s*=\s*False", "Unsafe torch.load(weights_only=False) found"),
        (r"\bpickle\.load\b", "Unsafe pickle.load found"),
        (r"\bshell\s*=\s*True\b", "Unsafe subprocess shell=True found"),
        (r"github\.com/.*/raw/main/models/", "Unverified GitHub raw model download found"),
        (r"raw\.githubusercontent\.com", "Unverified GitHub raw download found"),
    ]
    for fp in code_files:
        assert fp.is_file(), f"Missing expected production file: {fp}"
        text = fp.read_text(encoding="utf-8")
        for pattern, msg in forbidden_patterns:
            assert not re.search(pattern, text), f"{msg} in {fp.relative_to(REPO_ROOT)}"

    # Ensure zero credential JSON files or temp notices exist in repo root
    assert not (REPO_ROOT / "AGENT_SYNC_NOTICE.md").exists()
    assert not (REPO_ROOT / "kernel.errors.txt").exists()
    for p in REPO_ROOT.rglob("kaggle*.json"):
        if ".agents" not in p.parts and ".git" not in p.parts:
            raise AssertionError(f"Credential file leaked into workspace: {p}")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NTFS junction test")
def test_windows_ntfs_junctions_rejected_fail_closed(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (real_dir / "secret.onnx").write_bytes(b"secret")

    # 1. allowed_root itself is an NTFS junction
    root_junc = tmp_path / "root_junc"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(root_junc), str(real_dir)], check=True, capture_output=True)
    assert is_symlink_or_junction(root_junc) is True
    with pytest.raises(ModelIntegrityError, match="junction|symlink|Symlink"):
        validate_safe_file_path(root_junc / "secret.onnx", allowed_root=root_junc, must_exist=True)

    # 2. Internal NTFS junction inside allowed_root pointing to another subfolder inside allowed_root
    models = tmp_path / "models"
    sub_real = models / "sub_real"
    sub_real.mkdir(parents=True)
    (sub_real / "x.onnx").write_bytes(b"abc")
    alias_junc = models / "alias"
    subprocess.run(["cmd", "/c", "mklink", "/J", str(alias_junc), str(sub_real)], check=True, capture_output=True)
    with pytest.raises(ModelIntegrityError, match="junction|symlink|Symlink"):
        validate_safe_file_path(alias_junc / "x.onnx", allowed_root=models, must_exist=True)

    # 3. Relative allowed_root paired with absolute candidate containing '..'
    with pytest.raises(ModelIntegrityError, match="traversal"):
        validate_safe_file_path(models / "sub_real" / ".." / "sub_real" / "x.onnx", allowed_root=Path("."), must_exist=True)


def test_fetch_models_redirect_downgrade_zip_bomb_and_dir_dest_rejected(tmp_path: Path) -> None:
    # 1. HTTPS redirect handler must reject downgrade to HTTP or file://
    handler = fetch_models._HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://huggingface.co/immich-app/buffalo_l/resolve/abc/model.onnx")
    for bad_target in ("http://example.com/model.onnx", "file:///etc/passwd"):
        with pytest.raises(ModelIntegrityError, match="non-HTTPS"):
            handler.redirect_request(req, None, 302, "Found", {}, bad_target)

    # 2. Zip-Slip member path extracts strictly to out_path and enforces max_bytes cap
    zip_path = tmp_path / "payload.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("../../escaped.onnx", b"A" * 2048)

    out_ok = tmp_path / "safe.onnx"
    fetch_models._extract_single_zip_member(zip_path, "escaped.onnx", out_ok, max_bytes=2048)
    assert out_ok.is_file() and out_ok.stat().st_size == 2048
    assert not (tmp_path.parent.parent / "escaped.onnx").exists()

    out_bomb = tmp_path / "bomb.onnx"
    with pytest.raises(ModelIntegrityError, match="exceeds limit"):
        fetch_models._extract_single_zip_member(zip_path, "escaped.onnx", out_bomb, max_bytes=512)

    # 3. Existing directory at destination path rejected fail-closed before any network fetch
    models_d = tmp_path / "models_dir"
    models_d.mkdir()
    (models_d / "scrfd_10g.onnx").mkdir()
    assert fetch_models.fetch_artifacts(["scrfd_10g"], models_dir=models_d, verify_only=False) == 1
