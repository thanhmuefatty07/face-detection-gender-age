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
    ModelArtifactSpec,
    ModelIntegrityError,
    ModelMissingError,
    _is_exempt_macos_system_link,
    compute_sha256,
    is_symlink_or_junction,
    prepare_safe_ov_cache_dir,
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
            assert spec.url is not None and spec.url.startswith(
                "https://github.com/thanhmuefatty07/face-detection-gender-age/releases/download/v2.0.0-models/"
            )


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

    # 4. All 3 pinned production artifacts use HTTPS GitHub Releases allowlisted hosts & untrusted host fails closed
    for key, art in MODEL_REGISTRY.items():
        assert art.source_type == "https", key
        assert art.url is not None and art.url.startswith(
            "https://github.com/thanhmuefatty07/face-detection-gender-age/releases/download/v2.0.0-models/"
        ), (key, art.url)
        host = (urllib.parse.urlparse(art.url).hostname or "").lower()
        assert host in fetch_models.ALLOWED_HTTPS_HOSTS

    untrusted_spec = ModelArtifactSpec(
        key="evil",
        filename="evil.onnx",
        size_bytes=16,
        sha256="0" * 64,
        source_type="https",
        url="https://evil.example.com/evil.onnx",
    )
    with pytest.raises(ModelIntegrityError, match="unpinned URL"):
        fetch_models._download_https_verified(untrusted_spec, tmp_path / "evil.onnx")


def _make_dir_link_or_patch(tmp_path: Path, link_path: Path, target_dir: Path, monkeypatch) -> None:
    """Creates a real NTFS junction (Windows) or symlink (POSIX), falling back to monkeypatch if unprivileged."""
    if sys.platform == "win32":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_dir)],
            check=True,
            capture_output=True,
        )
        return
    try:
        link_path.symlink_to(target_dir, target_is_directory=True)
        return
    except OSError:
        orig_is_symlink = Path.is_symlink

        def _fake(self: Path) -> bool:
            if self == link_path:
                return True
            return orig_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", _fake)
        link_path.mkdir(parents=True, exist_ok=True)


def test_ancestor_symlink_junction_bypass_a_and_b_and_nul_root_blocked(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    real_base = tmp_path / "real_base"
    real_sub = real_base / "sub"
    real_sub.mkdir(parents=True)
    target_file = real_sub / "model.onnx"
    target_file.write_bytes(b"payload")

    link_dir = tmp_path / "ancestor_link"
    _make_dir_link_or_patch(tmp_path, link_dir, real_base, monkeypatch)
    nested_sub = link_dir / "sub"
    nested_file = nested_sub / "model.onnx"
    if not nested_file.exists():
        nested_sub.mkdir(parents=True, exist_ok=True)
        nested_file.write_bytes(b"payload")

    # BYPASS A: allowed_root=None with symlink/junction two levels up (ancestor_link/sub/model.onnx)
    with pytest.raises(ModelIntegrityError, match="Symlink|junction"):
        validate_safe_file_path(nested_file, allowed_root=None, must_exist=True)

    # BYPASS B: allowed_root itself lives beneath a symlink/junction ancestor (allowed_root=ancestor_link/sub)
    with pytest.raises(ModelIntegrityError, match="Symlink|junction"):
        validate_safe_file_path(nested_file, allowed_root=nested_sub, must_exist=True)

    # fetch_models._ensure_safe_models_dir also rejects symlink/junction ancestors
    with pytest.raises(ModelIntegrityError, match="Symlink|junction"):
        fetch_models._ensure_safe_models_dir(nested_sub)

    # fetch_models.fetch_artifacts catches ModelIntegrityError cleanly in BOTH verify_only and fetch modes
    assert fetch_models.fetch_artifacts(["scrfd_10g"], models_dir=nested_sub, verify_only=True) == 1
    assert "[FAIL]" in capsys.readouterr().err
    assert fetch_models.fetch_artifacts(["scrfd_10g"], models_dir=nested_sub, verify_only=False) == 1
    assert "[FAIL]" in capsys.readouterr().err

    # NUL byte in allowed_root raises ModelIntegrityError (never raw ValueError)
    with pytest.raises(ModelIntegrityError, match="NUL"):
        validate_safe_file_path("model.onnx", allowed_root="models\x00evil", must_exist=False)


def test_macos_system_mount_exemption_is_strictly_root_only(monkeypatch) -> None:
    from src.biometrics import models as models_mod

    monkeypatch.setattr(models_mod.sys, "platform", "darwin")
    for root_mount in ("/var", "/tmp", "/etc", "/private/var", "/private/tmp", "/private/etc"):
        assert _is_exempt_macos_system_link(Path(root_mount)) is True

    # User subdirectories named var/tmp/etc are NEVER exempt!
    for user_path in ("/Users/alice/var", "/var/folders/xx/symlink", "/tmp/evil_link", "/etc/custom"):
        assert _is_exempt_macos_system_link(Path(user_path)) is False

    monkeypatch.setattr(models_mod.sys, "platform", "linux")
    assert _is_exempt_macos_system_link(Path("/var")) is False


def test_ov_cache_symlink_or_readonly_disables_disk_cache(tmp_path: Path, monkeypatch) -> None:
    models_d = tmp_path / "models"
    models_d.mkdir()
    outside = tmp_path / "outside_cache"
    outside.mkdir()

    ov_cache_link = models_d / ".ov_cache"
    _make_dir_link_or_patch(tmp_path, ov_cache_link, outside, monkeypatch)
    assert prepare_safe_ov_cache_dir(models_d, "flagship_test") is None

    # Ancestor symlink/junction above models_dir and '..' in subdir_name also disable cache without writing outside
    outside_nested = outside / "nested"
    outside_nested.mkdir()
    anc_link = tmp_path / "ov_anc_link"
    _make_dir_link_or_patch(tmp_path, anc_link, outside, monkeypatch)
    assert prepare_safe_ov_cache_dir(anc_link / "nested", "probe") is None
    assert not (outside_nested / ".ov_cache").exists()
    assert prepare_safe_ov_cache_dir(tmp_path / "clean_models", "../escape") is None

    # Read-only / OSError on mkdir gracefully disables cache instead of crashing
    ro_models = tmp_path / "ro_models"
    ro_models.mkdir()
    orig_mkdir = Path.mkdir

    def _deny_mkdir(self: Path, *args, **kwargs):
        if ".ov_cache" in self.parts:
            raise PermissionError("read-only filesystem")
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", _deny_mkdir)
    assert prepare_safe_ov_cache_dir(ro_models, "scrfd_test") is None


def test_fetch_models_private_ip_redirect_and_content_length_fast_fail(tmp_path: Path, monkeypatch) -> None:
    # 1. Redirect handler blocks loopback, private, link-local, and localhost HTTPS targets
    handler = fetch_models._HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://huggingface.co/immich-app/buffalo_l/resolve/abc/model.onnx")
    for ssrf_target in (
        "https://127.0.0.1/model.onnx",
        "https://[::1]/model.onnx",
        "https://[::ffff:127.0.0.1]/model.onnx",
        "https://10.0.0.1/model.onnx",
        "https://100.64.0.1/model.onnx",
        "https://[2002:7f00:0001::1]/model.onnx",
        "https://2130706433/model.onnx",
        "https://127.1/model.onnx",
        "https://0x7f000001/model.onnx",
        "https://0177.0.0.1/model.onnx",
        "https://169.254.169.254/latest/meta-data",
        "https://192.168.1.50/model.onnx",
        "https://localhost/model.onnx",
        "https://user:pass@93.184.216.34/model.onnx",
        "https://[64:ff9b::7f00:1]/model.onnx",
        "https://[64:ff9b:1::a00:1]/model.onnx",
    ):
        with pytest.raises(ModelIntegrityError, match="Refusing redirect"):
            handler.redirect_request(req, None, 302, "Found", {}, ssrf_target)

    # --verify-only on a non-existent models_dir must fail closed WITHOUT creating the directory
    missing_dir = tmp_path / "nonexistent_verify_only_dir"
    assert fetch_models.fetch_artifacts(["scrfd_10g"], models_dir=missing_dir, verify_only=True) == 1
    assert not missing_dir.exists()

    # DNS-resolved private/loopback IP (DNS rebinding) is also blocked (hermetic mock DNS)
    monkeypatch.setattr(
        fetch_models.socket,
        "getaddrinfo",
        lambda host, port, type=0: [
            (2, 1, 6, "", ("127.0.0.1" if host == "rebind.example.com" else "93.184.216.34", 443))
        ],
    )
    with pytest.raises(ModelIntegrityError, match="Refusing redirect host"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://rebind.example.com/model.onnx")

    # 2. Mismatched Content-Length header fast-fails BEFORE reading response body
    read_called = {"flag": False}

    class _FakeResp:
        headers = {"Content-Length": "999999"}

        def geturl(self) -> str:
            return "https://huggingface.co/immich-app/buffalo_l/resolve/abc/model.onnx"

        def read(self, _n: int = -1) -> bytes:
            read_called["flag"] = True
            return b"should-not-be-read"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class _FakeOpener:
        def open(self, _req, timeout=120):
            return _FakeResp()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: _FakeOpener())
    spec = ModelArtifactSpec(
        key="test_art",
        filename="test_art.onnx",
        size_bytes=1024,
        sha256="0" * 64,
        source_type="https",
        url="https://huggingface.co/immich-app/buffalo_l/resolve/abc/model.onnx",
    )
    dest = tmp_path / "test_art.onnx"
    with pytest.raises(ModelIntegrityError, match="Content-Length mismatch"):
        fetch_models._download_https_verified(spec, dest)
    assert read_called["flag"] is False
    assert not dest.exists()

    # 2b. Pre-open _validate_https_target_url blocks DNS rebinding AND embedded creds BEFORE opener.open()
    open_called = {"flag": False}

    class _FailIfOpenedOpener:
        def open(self, _req, timeout=120):
            open_called["flag"] = True
            raise AssertionError("opener.open() must not be called when pre-open URL validation rejects target")

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: _FailIfOpenedOpener())
    monkeypatch.setattr(
        fetch_models.socket,
        "getaddrinfo",
        lambda host, port, type=0: [(2, 1, 6, "", ("127.0.0.1", 443))],
    )
    with pytest.raises(ModelIntegrityError, match="Refusing redirect host"):
        fetch_models._download_https_verified(spec, dest)
    assert open_called["flag"] is False
    assert not dest.exists()

    creds_spec = ModelArtifactSpec(
        key="test_creds",
        filename="test_art.onnx",
        size_bytes=1024,
        sha256="0" * 64,
        source_type="https",
        url="https://user:pass@huggingface.co/immich-app/buffalo_l/resolve/abc/model.onnx",
    )
    with pytest.raises(ModelIntegrityError, match="embedded credentials"):
        fetch_models._download_https_verified(creds_spec, dest)
    assert open_called["flag"] is False
    assert not dest.exists()

    # 3. Kaggle downloader passes timeout=600 and stages strictly inside stage_dir
    payload = b"verified-kaggle-artifact-bytes"
    import hashlib

    sha = hashlib.sha256(payload).hexdigest()
    k_spec = ModelArtifactSpec(
        key="k_test",
        filename="verified.json",
        size_bytes=len(payload),
        sha256=sha,
        source_type="kaggle",
        kaggle_dataset="owner/dataset",
        kaggle_filename="raw.json",
    )
    seen_timeout = {"val": None}

    def _fake_kaggle_run(cmd, env=None, capture_output=True, text=True, check=False, timeout=None):
        seen_timeout["val"] = timeout
        out_dir = Path(cmd[cmd.index("-p") + 1])
        (out_dir / "raw.json").write_bytes(payload)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(fetch_models.shutil, "which", lambda _name: "kaggle")
    monkeypatch.setattr(fetch_models.subprocess, "run", _fake_kaggle_run)
    k_dest = tmp_path / "verified.json"
    fetch_models._download_kaggle_verified(k_spec, k_dest)
    assert seen_timeout["val"] == 600
    assert k_dest.read_bytes() == payload
    # Zero lingering .fetch_stage_* or .tmp.* files
    assert [p.name for p in tmp_path.iterdir()] == ["verified.json"]
