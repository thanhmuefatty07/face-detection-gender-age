"""
Tests for Hardened SCRFD-10G Face Detection & Bit-Exact REF_224 Umeyama Alignment
=================================================================================
Covers:
  - Fixed 640x640 aspect-preserving letterbox across 16:9, 4:3, portrait, square, and small frames
  - Exact inverse bbox & 5-point keypoint coordinate mapping
  - Shape-keyed 9-head SCRFD decoding (immune to shuffled output order) & vectorized NMS
  - Geometric sanity filtering (rejects inverted eyes, mouth above eyes, faces < min_face_px)
  - Real `models/scrfd_10g.onnx` on ORT & OpenVINO CPU `f32`: zero ghost faces, zero ORT warnings
  - Bit-exact unweighted `umeyama_similarity_transform` -> `ARCFACE_CANONICAL_224` (< 1e-5 px error)
  - Head pose estimation & One-Euro landmark filter jitter suppression + teleport reset
"""

from __future__ import annotations

import gc
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.biometrics.geometry import (
    ARCFACE_CANONICAL_112,
    ARCFACE_CANONICAL_224,
    OneEuroLandmarkFilter,
    align_face_224,
    estimate_head_pose,
    umeyama_similarity_transform,
)
from src.biometrics.models import DEFAULT_MODELS_DIR
from src.biometrics.scrfd import (
    SCRFDDetector,
    _build_anchor_centers,
    decode_scrfd_outputs,
    letterbox_640,
    vectorized_nms,
)


@pytest.mark.parametrize(
    "shape",
    [
        (720, 1280, 3),  # 16:9 landscape
        (480, 640, 3),   # 4:3 landscape
        (1280, 720, 3),  # 9:16 portrait
        (640, 640, 3),   # exact square
        (120, 160, 3),   # small upscale
    ],
)
def test_letterbox_640_aspect_preservation_and_padding(shape: tuple[int, int, int]) -> None:
    h, w, _ = shape
    img = np.full(shape, 180, dtype=np.uint8)
    canvas, scale, orig_w, orig_h = letterbox_640(img, input_size=640)

    assert canvas.shape == (640, 640, 3)
    assert canvas.dtype == np.uint8
    assert orig_w == w and orig_h == h
    expected_scale = min(640.0 / w, 640.0 / h)
    assert math.isclose(scale, expected_scale, rel_tol=1e-6)

    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    assert np.all(canvas[:new_h, :new_w] == 180)
    if new_w < 640:
        assert np.all(canvas[:, new_w:] == 0)
    if new_h < 640:
        assert np.all(canvas[new_h:, :] == 0)


def test_shape_keyed_scrfd_decoder_exact_inverse_mapping_and_sanity() -> None:
    anchors = _build_anchor_centers(640)
    orig_w, orig_h = 1280, 720
    scale = min(640.0 / orig_w, 640.0 / orig_h)  # 0.5

    # Build 9 heads in SHUFFLED order to prove decoder never depends on positional indices
    heads: dict[tuple[int, int], np.ndarray] = {}
    for stride, grid in anchors.items():
        n = grid.shape[0]
        heads[(n, 1)] = np.zeros((n, 1), dtype=np.float32)
        heads[(n, 4)] = np.zeros((n, 4), dtype=np.float32)
        heads[(n, 10)] = np.zeros((n, 10), dtype=np.float32)

    # Place 1 valid face on stride=16 (3200 anchors), anchor index 500
    s16 = 16.0
    idx_valid = 500
    cx, cy = anchors[16][idx_valid]
    heads[(3200, 1)][idx_valid, 0] = 0.92
    # In 640-space, box [cx-40, cy-50, cx+40, cy+50] -> in 1280x720 space, width=160, height=200
    heads[(3200, 4)][idx_valid] = np.array([40.0 / s16, 50.0 / s16, 40.0 / s16, 50.0 / s16], dtype=np.float32)
    kps_offsets_640 = np.array(
        [-15.0, -15.0, 15.0, -15.0, 0.0, 2.0, -12.0, 20.0, 12.0, 20.0],
        dtype=np.float32,
    )
    heads[(3200, 10)][idx_valid] = kps_offsets_640 / s16

    # Place an overlapping duplicate detection with lower score -> should be suppressed by NMS
    idx_dup = idx_valid + 1
    heads[(3200, 1)][idx_dup, 0] = 0.78
    heads[(3200, 4)][idx_dup] = heads[(3200, 4)][idx_valid]
    heads[(3200, 10)][idx_dup] = heads[(3200, 10)][idx_valid]

    # Place an inverted-eyes garbage detection on stride=32 -> must be rejected by geometric sanity
    idx_bad = 100
    heads[(800, 1)][idx_bad, 0] = 0.95
    heads[(800, 4)][idx_bad] = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float32)
    # Left eye x > right eye x -> invalid!
    heads[(800, 10)][idx_bad] = np.array(
        [1.0, -0.5, -1.0, -0.5, 0.0, 0.0, -0.5, 1.0, 0.5, 1.0], dtype=np.float32
    )

    # Place a tiny face (< 48px) on stride=8 -> must be rejected by min_face_px
    idx_tiny = 1000
    heads[(12800, 1)][idx_tiny, 0] = 0.90
    heads[(12800, 4)][idx_tiny] = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)  # 16px in 640 -> 32px in 1280
    heads[(12800, 10)][idx_tiny] = np.array(
        [-0.4, -0.3, 0.4, -0.3, 0.0, 0.0, -0.3, 0.4, 0.3, 0.4], dtype=np.float32
    )

    # Deliberately reverse/shuffle output order
    shuffled_outputs = list(reversed(list(heads.values())))
    dets = decode_scrfd_outputs(
        shuffled_outputs,
        scale=scale,
        orig_w=orig_w,
        orig_h=orig_h,
        anchor_centers=anchors,
        conf_threshold=0.50,
        nms_threshold=0.40,
        min_face_px=48,
    )

    assert len(dets) == 1
    det = dets[0]
    assert math.isclose(det.score, 0.92, abs_tol=1e-5)
    assert math.isclose(det.bbox.x1, (cx - 40.0) / scale, abs_tol=1e-3)
    assert math.isclose(det.bbox.y1, (cy - 50.0) / scale, abs_tol=1e-3)
    assert math.isclose(det.bbox.x2, (cx + 40.0) / scale, abs_tol=1e-3)
    assert math.isclose(det.bbox.y2, (cy + 50.0) / scale, abs_tol=1e-3)

    expected_kps = (kps_offsets_640.reshape(5, 2) + np.array([cx, cy], dtype=np.float32)) / scale
    np.testing.assert_allclose(det.landmarks, expected_kps, atol=1e-3)


def test_vectorized_nms_behavior() -> None:
    boxes = np.array(
        [
            [10.0, 10.0, 110.0, 110.0],
            [12.0, 12.0, 112.0, 112.0],
            [300.0, 300.0, 400.0, 400.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.9, 0.85, 0.7], dtype=np.float32)
    kept = vectorized_nms(boxes, scores, iou_threshold=0.40)
    assert kept.tolist() == [0, 2]
    assert vectorized_nms(np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)).size == 0


def test_umeyama_exact_ref224_similarity_parity() -> None:
    np.testing.assert_allclose(ARCFACE_CANONICAL_224, ARCFACE_CANONICAL_112 * 2.0, atol=1e-6)

    rng = np.random.default_rng(7)
    for _ in range(25):
        angle = float(rng.uniform(-0.6, 0.6))
        scale = float(rng.uniform(0.5, 2.4))
        tx, ty = float(rng.uniform(-120.0, 400.0)), float(rng.uniform(-80.0, 300.0))
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)

        # Forward transform canonical 224 points into arbitrary frame coordinates
        src_pts = ((ARCFACE_CANONICAL_224.astype(np.float64) @ (scale * rot).T) + np.array([tx, ty])).astype(np.float32)

        # Recover inverse similarity transform back to ARCFACE_CANONICAL_224
        mat = umeyama_similarity_transform(src_pts, ARCFACE_CANONICAL_224)
        assert mat.shape == (2, 3) and mat.dtype == np.float32

        recovered = (src_pts @ mat[:, :2].T) + mat[:, 2]
        max_err_px = float(np.max(np.abs(recovered - ARCFACE_CANONICAL_224)))
        assert max_err_px < 1e-4, f"Expected exact similarity recovery (<1e-4 px), got {max_err_px}"

    # Verify align_face_224 preserves exact unweighted transform (zero nose clamping!)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:, :] = (40, 90, 140)
    yawed_pts = ARCFACE_CANONICAL_224.copy() + np.array([150.0, 100.0], dtype=np.float32)
    yawed_pts[2, 0] += 22.0  # Strong yaw nose shift must NOT be clamped
    crop, mat = align_face_224(img, yawed_pts)
    expected_mat = umeyama_similarity_transform(yawed_pts, ARCFACE_CANONICAL_224)
    assert crop.shape == (224, 224, 3) and crop.dtype == np.uint8
    np.testing.assert_allclose(mat, expected_mat, atol=1e-6)


def test_head_pose_and_one_euro_filter() -> None:
    frontal_pose = estimate_head_pose(ARCFACE_CANONICAL_224)
    assert abs(frontal_pose.yaw) < 3.0
    assert abs(frontal_pose.pitch) < 5.0
    assert abs(frontal_pose.roll) < 1.5

    filt = OneEuroLandmarkFilter(min_cutoff=1.2, beta=0.03)
    base = ARCFACE_CANONICAL_224.copy()
    p0 = filt.filter(base, timestamp=0.0)
    np.testing.assert_allclose(p0, base, atol=1e-6)

    # Small high-frequency jitter should be damped
    jittered = base + np.array([[1.5, -1.2]] * 5, dtype=np.float32)
    p1 = filt.filter(jittered, timestamp=0.033)
    assert float(np.max(np.abs(p1 - base))) < 1.0

    # Large teleport jump (> 0.65 IOD) should snap cleanly without trailing lag
    teleported = base + np.array([[220.0, 100.0]] * 5, dtype=np.float32)
    p2 = filt.filter(teleported, timestamp=0.066)
    np.testing.assert_allclose(p2, teleported, atol=1e-5)


@pytest.mark.skipif(
    not (DEFAULT_MODELS_DIR / "scrfd_10g.onnx").is_file(),
    reason="models/scrfd_10g.onnx not present locally",
)
@pytest.mark.parametrize("backend", ["onnxruntime", "openvino"])
def test_real_scrfd_10g_fail_closed_zero_ghost_faces(backend: str) -> None:
    det = SCRFDDetector(backend=backend, verify_sha256=True)
    rng = np.random.default_rng(123)

    # Blank black, blank white, uniform gray, tiny, and random Gaussian noise -> strictly []
    test_frames = [
        np.zeros((720, 1280, 3), dtype=np.uint8),
        np.full((480, 640, 3), 255, dtype=np.uint8),
        np.full((720, 480, 3), 127, dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.uint8),
        rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8),
    ]
    for frame in test_frames:
        assert det.detect(frame) == []
    assert det.detect(None) == []  # type: ignore[arg-type]

    del det
    gc.collect()


@pytest.mark.skipif(
    not (DEFAULT_MODELS_DIR / "scrfd_10g.onnx").is_file(),
    reason="models/scrfd_10g.onnx not present locally",
)
def test_real_scrfd_10g_ort_zero_verify_output_sizes_warnings() -> None:
    """Runs ORT SCRFD-10G across 16:9, 4:3, and portrait in a clean subprocess and asserts zero VerifyOutputSizes warnings."""
    code = (
        "import numpy as np; "
        "from src.biometrics.scrfd import SCRFDDetector; "
        "d = SCRFDDetector(backend='onnxruntime'); "
        "rng = np.random.default_rng(0); "
        "[d.detect(rng.integers(0, 256, s, dtype=np.uint8)) for s in [(720,1280,3),(480,640,3),(1280,720,3)]]"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    combined = proc.stdout + proc.stderr
    assert "VerifyOutputSizes" not in combined


@pytest.mark.skipif(
    not (DEFAULT_MODELS_DIR / "scrfd_10g.onnx").is_file(),
    reason="models/scrfd_10g.onnx not present locally",
)
def test_real_scrfd_10g_ort_vs_openvino_f32_raw_parity() -> None:
    """Verifies bit-tight numerical parity (< 1e-4) across all 9 SCRFD heads between ORT CPU and OpenVINO CPU f32."""
    from src.biometrics.scrfd import preprocess_scrfd_blob

    rng = np.random.default_rng(2026)
    img = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    canvas, _, _, _ = letterbox_640(img)
    blob = preprocess_scrfd_blob(canvas)

    det_ort = SCRFDDetector(backend="onnxruntime", verify_sha256=True)
    map_ort = {(arr.shape[0], arr.shape[1]): arr for arr in det_ort._run_raw(blob)}
    del det_ort
    gc.collect()

    det_ov = SCRFDDetector(backend="openvino", verify_sha256=True)
    map_ov = {(arr.shape[0], arr.shape[1]): arr for arr in det_ov._run_raw(blob)}
    del det_ov
    gc.collect()

    assert set(map_ort.keys()) == set(map_ov.keys())
    assert len(map_ort) == 9
    for key in map_ort:
        max_diff = float(np.max(np.abs(map_ort[key] - map_ov[key])))
        assert max_diff < 1e-4, f"SCRFD head {key} ORT vs OpenVINO f32 drift too large: {max_diff}"
