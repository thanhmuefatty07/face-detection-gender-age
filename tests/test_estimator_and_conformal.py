"""
Tests for Torch-Free Flagship V2 Estimator & 1D Mondrian Conformal-90 Calibration
=================================================================================
Covers:
  - 1D `pred_age`-band Mondrian Conformal-90 math across all 6 bands (`0-5`..`75+`)
  - Exact `std_floor = 0.25` clamping & ZERO std inflation
  - Strict RFC-8259 JSON parsing (rejects NaN / Infinity)
  - Complete 23-bracket partition of `[0, 100]` with zero gaps or overlaps
  - Real `models/chronos_v2_flagship.onnx` OpenVINO CPU `f32` vs ONNX Runtime CPU parity:
    `|age_ov - age_ort| < 1e-3y`, `|gender_ov - gender_ort| < 1e-4`, `reid cosine > 0.9999`
  - Horizontal Flip-TTA finite output, range-only HUD formatting, and unit-norm 128-D Re-ID
"""

from __future__ import annotations

import gc
import math
import re
import sys

import numpy as np
import pytest

from src.biometrics.conformal import (
    CONFORMAL_AGE_BANDS,
    FINE_AGE_INTERVALS,
    ConformalAgeCalibrator,
    decode_age_bracket_23,
    get_conformal_age_band,
    get_fine_interval_for_age,
    integrate_101_to_23_brackets,
)
from src.biometrics.estimator import FlagshipEstimator
from src.biometrics.models import DEFAULT_MODELS_DIR, ModelIntegrityError


def test_fine_23_brackets_partition_0_to_100() -> None:
    covered = []
    for name, lo, hi in FINE_AGE_INTERVALS:
        assert 3 <= (hi - lo + 1) <= 5
        assert name == f"{lo}-{hi}"
        covered.extend(range(lo, hi + 1))
    assert covered == list(range(101))
    assert len(FINE_AGE_INTERVALS) == 23

    for age in (0.0, 2.4, 17.9, 25.0, 64.9, 100.0):
        b_name, b_idx, b_lo, b_hi = get_fine_interval_for_age(age)
        assert FINE_AGE_INTERVALS[b_idx] == (b_name, b_lo, b_hi)


def test_conformal_6_bands_and_std_floor_exact_math() -> None:
    band_q90 = {
        "0-5": 4.3550,
        "6-17": 3.8967,
        "18-39": 2.3205,
        "40-64": 3.1245,
        "65-74": 4.5762,
        "75+": 4.1715,
    }
    cal = ConformalAgeCalibrator(band_quantiles_90=band_q90, global_quantile_90=3.1712, std_floor=0.25)

    assert get_conformal_age_band(0.0) == "0-5"
    assert get_conformal_age_band(5.99) == "0-5"
    assert get_conformal_age_band(6.0) == "6-17"
    assert get_conformal_age_band(17.99) == "6-17"
    assert get_conformal_age_band(18.0) == "18-39"
    assert get_conformal_age_band(39.99) == "18-39"
    assert get_conformal_age_band(40.0) == "40-64"
    assert get_conformal_age_band(64.99) == "40-64"
    assert get_conformal_age_band(65.0) == "65-74"
    assert get_conformal_age_band(74.99) == "65-74"
    assert get_conformal_age_band(75.0) == "75+"
    assert get_conformal_age_band(100.0) == "75+"

    # Exact formula check with ZERO std inflation
    iv = cal.predict_interval(pred_age=28.0, aleatoric_std=2.5)
    assert iv.age_band == "18-39"
    assert math.isclose(iv.quantile_90, 2.3205, abs_tol=1e-6)
    assert math.isclose(iv.sigma, 2.5, abs_tol=1e-6)
    # 28.0 +/- 2.3205 * 2.5 = 28.0 +/- 5.80125 -> [22, 34]
    assert (iv.age_lo, iv.age_hi) == (22, 34)
    assert iv.label == "22-34y"

    # std_floor = 0.25 enforcement from log_variance = -6.0 (exp(-3) ~= 0.0498 < 0.25)
    iv_floor = cal.predict_interval(pred_age=28.0, log_variance=-6.0)
    assert math.isclose(iv_floor.sigma, 0.25, abs_tol=1e-9)
    assert (iv_floor.age_lo, iv_floor.age_hi) == (27, 29)

    # Boundary clamping at 0 and 100 (including out-of-range caller inputs)
    iv_low = cal.predict_interval(pred_age=1.0, aleatoric_std=3.0)
    assert iv_low.age_lo == 0 and iv_low.age_hi >= 1
    iv_hi = cal.predict_interval(pred_age=98.0, aleatoric_std=3.0)
    assert iv_hi.age_hi == 100 and iv_hi.age_lo <= 98
    iv_neg = cal.predict_interval(pred_age=-5.0, aleatoric_std=1.0)
    assert iv_neg.age_lo == 0 and iv_neg.age_hi > 0
    iv_over = cal.predict_interval(pred_age=105.0, aleatoric_std=1.0)
    assert iv_over.age_hi == 100 and iv_over.age_lo < 100


def test_conformal_rejects_non_rfc8259_nan_json(tmp_path) -> None:
    bad_json = tmp_path / "bad_cal.json"
    bad_json.write_text('{"conformal_std_floor": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="RFC-8259"):
        ConformalAgeCalibrator.from_json_file(bad_json, verify_sha256=False)


def test_23_bracket_integration_and_logits_fallback() -> None:
    probs_101 = np.zeros(101, dtype=np.float32)
    probs_101[28] = 1.0
    probs_23 = integrate_101_to_23_brackets(probs_101)
    assert probs_23.shape == (23,)
    assert math.isclose(float(probs_23.sum()), 1.0, abs_tol=1e-6)
    name, idx, conf, _ = decode_age_bracket_23(expected_age=28.0, probs_101=probs_101)
    assert name == "26-30"
    assert idx == 8
    assert math.isclose(conf, 1.0, abs_tol=1e-5)

    # Logits fallback when probs_101 is omitted
    logits_23 = np.zeros(23, dtype=np.float32)
    logits_23[8] = 6.0
    name2, idx2, conf2, p23 = decode_age_bracket_23(expected_age=28.0, probs_101=None, interval_logits_23=logits_23)
    assert name2 == "26-30" and idx2 == 8 and conf2 > 0.90 and p23.shape == (23,)


@pytest.mark.skipif(
    not (
        (DEFAULT_MODELS_DIR / "chronos_v2_flagship.onnx").is_file()
        and (DEFAULT_MODELS_DIR / "chronos_v2_flagship_calibration.json").is_file()
    ),
    reason="Flagship V2 ONNX or calibration JSON not present locally",
)
def test_real_flagship_calibration_json_verified() -> None:
    cal = ConformalAgeCalibrator.from_json_file(verify_sha256=True)
    assert math.isclose(cal.std_floor, 0.25, abs_tol=1e-9)
    assert len(cal.band_quantiles_90) == len(CONFORMAL_AGE_BANDS)
    for band, _, _ in CONFORMAL_AGE_BANDS:
        assert cal.band_quantiles_90[band] > 1.0


@pytest.mark.skipif(
    not (
        (DEFAULT_MODELS_DIR / "chronos_v2_flagship.onnx").is_file()
        and (DEFAULT_MODELS_DIR / "chronos_v2_flagship_calibration.json").is_file()
    ),
    reason="Flagship V2 ONNX or calibration JSON not present locally",
)
def test_real_flagship_openvino_f32_vs_onnxruntime_cpu_parity(synthetic_face_crop_224: np.ndarray) -> None:
    """
    Runs real `models/chronos_v2_flagship.onnx` sequentially on OpenVINO CPU `f32` and ONNX Runtime CPU
    (freeing memory between sessions to stay low-RSS on 3.86 GiB RAM) and verifies exact numerical parity.
    """
    # 1. OpenVINO CPU f32
    est_ov = FlagshipEstimator(backend="openvino", flip_tta=False, verify_sha256=True)
    assert est_ov.backend_name == "openvino:CPU:f32"
    res_ov_single = est_ov.predict(synthetic_face_crop_224, flip_tta=False)
    res_ov_tta = est_ov.predict(synthetic_face_crop_224, flip_tta=True)

    # Verify OpenVINO disk cache directory was keyed with blake2b digest
    cache_dirs = list((DEFAULT_MODELS_DIR / ".ov_cache").glob("flagship_*"))
    assert len(cache_dirs) >= 1

    del est_ov
    gc.collect()

    # 2. ONNX Runtime (strictly excludes broken CoreMLExecutionProvider on macOS)
    est_ort = FlagshipEstimator(backend="onnxruntime", flip_tta=False, verify_sha256=True)
    assert est_ort.backend_name.startswith("onnxruntime:")
    assert est_ort.backend_name != "onnxruntime:CoreMLExecutionProvider"
    res_ort_single = est_ort.predict(synthetic_face_crop_224, flip_tta=False)
    res_ort_tta = est_ort.predict(synthetic_face_crop_224, flip_tta=True)

    # Strict FP32 parity gates (single-pass & Flip-TTA) on CPUExecutionProvider;
    # <0.01y cross-runtime gate when ORT runs on CUDAExecutionProvider.
    is_ort_cpu_fp32 = est_ort.backend_name == "onnxruntime:CPUExecutionProvider"
    max_age_tol = 1e-3 if is_ort_cpu_fp32 else 0.01
    max_gender_tol = 1e-4 if is_ort_cpu_fp32 else 0.01
    max_std_tol = 1e-3 if is_ort_cpu_fp32 else 0.02
    min_reid_cos = 0.9999 if is_ort_cpu_fp32 else 0.999

    del est_ort
    gc.collect()

    for ov_r, ort_r in ((res_ov_single, res_ort_single), (res_ov_tta, res_ort_tta)):
        age_delta = abs(ov_r.age_expected - ort_r.age_expected)
        gender_delta = abs(ov_r.female_probability - ort_r.female_probability)
        std_delta = abs(ov_r.aleatoric_std - ort_r.aleatoric_std)
        reid_cos = float(np.dot(ov_r.reid_embedding, ort_r.reid_embedding))

        assert age_delta < max_age_tol, f"Age parity drift too large: {age_delta} (tol={max_age_tol})"
        assert gender_delta < max_gender_tol, f"Gender parity drift too large: {gender_delta}"
        assert std_delta < max_std_tol, f"Std parity drift too large: {std_delta}"
        assert reid_cos > min_reid_cos, f"Re-ID cosine drift too large: {reid_cos}"

        # Structural & HUD invariants
        assert ov_r.reid_embedding.shape == (128,)
        assert math.isclose(float(np.linalg.norm(ov_r.reid_embedding)), 1.0, abs_tol=1e-4)
        assert 0 <= ov_r.age_range_90[0] <= ov_r.age_range_90[1] <= 100
        assert re.match(r"^\d+-\d+y \| (Female|Male) \d+%$", ov_r.hud_label())
        assert f"{ov_r.age_expected:.1f}" not in ov_r.hud_label()

    assert "torch" not in sys.modules


def test_estimator_rejects_tampered_onnx_sha256(tmp_path) -> None:
    fake_onnx = tmp_path / "chronos_v2_flagship.onnx"
    fake_onnx.write_bytes(b"corrupted-onnx-payload")
    with pytest.raises(ModelIntegrityError):
        FlagshipEstimator(model_path=fake_onnx, verify_sha256=True)


def test_estimator_microbatch_chunking_preserves_order_and_handles_empty(synthetic_face_crop_224: np.ndarray) -> None:
    est = object.__new__(FlagshipEstimator)
    est.input_size = 224
    est.flip_tta = False
    est.max_batch_size = 2
    est.calibrator = ConformalAgeCalibrator(
        band_quantiles_90={
            "0-5": 4.3550,
            "6-17": 3.8967,
            "18-39": 2.3205,
            "40-64": 3.1245,
            "65-74": 4.5762,
            "75+": 4.1715,
        },
        global_quantile_90=3.1712,
        std_floor=0.25,
    )
    chunk_sizes: list[int] = []

    def _fake_forward(batch_nchw: np.ndarray) -> dict[str, np.ndarray]:
        b = batch_nchw.shape[0]
        chunk_sizes.append(b)
        age_logits = np.zeros((b, 101), dtype=np.float32)
        # Encode mean pixel intensity into peak age bin so we verify ordering across chunks
        for i in range(b):
            peak = int(np.clip(round((float(batch_nchw[i].mean()) + 1.0) * 40.0), 5, 80))
            age_logits[i, peak] = 12.0
        return {
            "age_logits": age_logits,
            "gender_logit": np.full((b,), 2.0, dtype=np.float32),
            "log_variance": np.zeros((b,), dtype=np.float32),
            "reid_embedding": np.ones((b, 128), dtype=np.float32),
        }

    est._run_forward = _fake_forward  # type: ignore[method-assign]
    assert est.predict_batch([]) == []

    crops = [np.full((224, 224, 3), val, dtype=np.uint8) for val in (40, 80, 120, 160, 200)]
    results = est.predict_batch(crops, flip_tta=True)
    assert len(results) == 5
    # max_batch_size=2 with flip_tta=True -> chunks of 2, 2, 1 => forward batch sizes 4, 4, 2
    assert chunk_sizes == [4, 4, 2]
    ages = [r.age_expected for r in results]
    assert ages == sorted(ages) and ages[0] < ages[-1]
