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
    ConformalInterval,
    _round_half_up_int,
    compute_tight_age_interval,
    decode_age_bracket_23,
    get_conformal_age_band,
    get_fine_interval_for_age,
    integrate_101_to_23_brackets,
)
from src.biometrics.estimator import FlagshipEstimator, _softmax_rows, preprocess_aligned_crops
from src.biometrics.geometry import normalize_bgr_uint8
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
        assert ov_r.age_range_tight is not None
        assert ort_r.age_range_tight is not None
        assert ov_r.age_range_90[0] <= ov_r.age_range_tight[0] <= ov_r.age_range_tight[1] <= ov_r.age_range_90[1]
        assert (ov_r.age_range_tight[1] - ov_r.age_range_tight[0]) <= 5
        assert (ort_r.age_range_tight[1] - ort_r.age_range_tight[0]) <= 5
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


def test_compute_tight_age_interval_clamping_min_width_and_fallback() -> None:
    ages = np.arange(101, dtype=np.float64)
    # 1. Default Tight <=5y ([P25, P75] IQR) on Gaussian around 28 with std=3 -> compact 4y interval inside Conformal-90
    gauss = np.exp(-0.5 * ((ages - 28.0) / 3.0) ** 2)
    gauss = (gauss / gauss.sum()).astype(np.float32)
    conf_iv = ConformalInterval(age_lo=21, age_hi=35, label="21-35y", age_band="18-39", quantile_90=2.3205, sigma=3.0)
    lo, hi, raw_lo, raw_hi = compute_tight_age_interval(28.0, gauss, conf_iv)
    assert conf_iv.age_lo <= lo <= hi <= conf_iv.age_hi
    assert 2 <= (hi - lo) <= 5
    assert (lo, hi) == (26, 30)
    assert math.isclose(raw_lo, 28.0 - 0.6745 * 3.0, abs_tol=0.15)
    assert math.isclose(raw_hi, 28.0 + 0.6745 * 3.0, abs_tol=0.15)

    # 2. Sharp delta spike at age 28 -> enforces min_width=2 -> (27, 29)
    spike = np.zeros(101, dtype=np.float32)
    spike[28] = 1.0
    lo_s, hi_s, _, _ = compute_tight_age_interval(28.0, spike, conf_iv, min_width=2)
    assert (lo_s, hi_s) == (27, 29)

    # 3. Boundary ages 0 and 100 respect [0, 100] and min_width=2
    spike0 = np.zeros(101, dtype=np.float32)
    spike0[0] = 1.0
    c0 = ConformalInterval(age_lo=0, age_hi=5, label="0-5y", age_band="0-5", quantile_90=4.355, sigma=1.0)
    assert compute_tight_age_interval(0.0, spike0, c0, min_width=2)[:2] == (0, 2)

    spike100 = np.zeros(101, dtype=np.float32)
    spike100[100] = 1.0
    c100 = ConformalInterval(age_lo=94, age_hi=100, label="94-100y", age_band="75+", quantile_90=4.17, sigma=1.4)
    assert compute_tight_age_interval(100.0, spike100, c100, min_width=2)[:2] == (98, 100)

    # 4. Bimodal OOD distribution (50% at 15, 50% at 55) stays clamped inside Conformal-90 AND <= 5y by default;
    #    max_width=None still clamps strictly inside Conformal-90!
    bimodal = np.zeros(101, dtype=np.float32)
    bimodal[15] = 0.5
    bimodal[55] = 0.5
    narrow_conf = ConformalInterval(age_lo=28, age_hi=38, label="28-38y", age_band="18-39", quantile_90=2.32, sigma=2.0)
    lo_b, hi_b, raw_lo_b, raw_hi_b = compute_tight_age_interval(35.0, bimodal, narrow_conf, min_width=2)
    assert narrow_conf.age_lo <= lo_b <= hi_b <= narrow_conf.age_hi
    assert (hi_b - lo_b) == 5
    assert (raw_hi_b - raw_lo_b) <= 5.0
    assert narrow_conf.age_lo <= raw_lo_b <= raw_hi_b <= narrow_conf.age_hi

    lo_uncap, hi_uncap, _, _ = compute_tight_age_interval(35.0, bimodal, narrow_conf, min_width=2, max_width=None)
    assert (lo_uncap, hi_uncap) == (28, 38)

    # 5. Conformal-90 narrower than min_width=2 stays clamped within Conformal-90
    tiny_conf = ConformalInterval(age_lo=27, age_hi=28, label="27-28y", age_band="18-39", quantile_90=2.32, sigma=0.25)
    assert compute_tight_age_interval(27.5, spike, tiny_conf, min_width=2)[:2] == (27, 28)

    # 6. Safe Gaussian fallback when probs_101 is None or NaN-corrupted
    lo_fb, hi_fb, _, _ = compute_tight_age_interval(28.0, None, conf_iv, min_width=2)
    assert conf_iv.age_lo <= lo_fb <= hi_fb <= conf_iv.age_hi
    assert 2 <= (hi_fb - lo_fb) <= 5

    nan_probs = np.full(101, np.nan, dtype=np.float32)
    lo_nan, hi_nan, _, _ = compute_tight_age_interval(28.0, nan_probs, conf_iv, min_width=2)
    assert (lo_nan, hi_nan) == (lo_fb, hi_fb)

    # 7. Huge float64 probabilities (1e308) normalize without float64 sum overflow warnings,
    #    and non-finite conformal_interval.sigma degrades safely to std_floor
    import warnings

    huge_probs = np.zeros(101, dtype=np.float64)
    huge_probs[28] = 1e308
    huge_probs[29] = 1e308
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lo_h, hi_h, _, _ = compute_tight_age_interval(28.5, huge_probs, conf_iv, min_width=2)
        p23_h = integrate_101_to_23_brackets(huge_probs)
    assert not caught
    assert (lo_h, hi_h) == (28, 30) or (lo_h, hi_h) == (27, 29)
    assert math.isclose(float(p23_h.sum()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(p23_h[8]), 1.0, abs_tol=1e-6)

    nan_sig_conf = ConformalInterval(
        age_lo=21, age_hi=35, label="21-35y", age_band="18-39", quantile_90=2.3205, sigma=float("nan")
    )
    lo_ns, hi_ns, _, _ = compute_tight_age_interval(28.0, None, nan_sig_conf, min_width=2)
    assert (lo_ns, hi_ns) == (27, 29)


def test_compute_tight_age_interval_max_width_5_skew_ood_ulp_and_validation() -> None:
    ages = np.arange(101, dtype=np.float64)
    wide_conf = ConformalInterval(age_lo=0, age_hi=100, label="0-100y", age_band="40-64", quantile_90=3.1245, sigma=18.0)

    # 1. Sweep sharp -> typical -> very noisy Gaussians: natural 2-4y when confident, hard-capped at 5y when noisy
    for std_val in (0.5, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0):
        g = np.exp(-0.5 * ((ages - 34.0) / std_val) ** 2)
        g = (g / g.sum()).astype(np.float32)
        lo, hi, raw_lo, raw_hi = compute_tight_age_interval(34.0, g, wide_conf)
        assert 2 <= (hi - lo) <= 5
        assert (raw_hi - raw_lo) <= 5.0
        if std_val <= 2.0:
            assert (hi - lo) <= 3
        if std_val >= 6.0:
            assert (hi - lo) == 5

    # 2. Skewed, bimodal, uniform OOD, and large-sigma Gaussian fallback all enforce hi - lo <= 5
    right_skew = np.zeros(101, dtype=np.float32)
    right_skew[24] = 0.70
    right_skew[44] = 0.30
    left_skew = np.zeros(101, dtype=np.float32)
    left_skew[60] = 0.70
    left_skew[35] = 0.30
    uniform = np.full(101, 1.0 / 101.0, dtype=np.float32)

    for exp_age, probs in (
        (30.0, right_skew),
        (52.5, left_skew),
        (50.0, uniform),
        (42.0, None),
    ):
        lo, hi, raw_lo, raw_hi = compute_tight_age_interval(exp_age, probs, wide_conf)
        assert 0 <= lo <= hi <= 100
        assert 2 <= (hi - lo) <= 5
        assert (raw_hi - raw_lo) <= 5.0

    # 3. Boundary ages near 0 and 100 with wide distributions stay inside [0, 100] and <= 5y
    for edge_age in (0.0, 0.4, 1.2, 98.8, 99.6, 100.0):
        lo, hi, raw_lo, raw_hi = compute_tight_age_interval(edge_age, uniform, wide_conf)
        assert 0 <= lo <= hi <= 100
        assert 2 <= (hi - lo) <= 5
        assert (raw_hi - raw_lo) <= 5.0

    # 4. Float64 ULP boundary rounding traps across power-of-2 exponents (2, 4, 8, 16, 32, 64),
    #    including sub-ULP subtraction cancellation (e.g. 3.0 - 2^-51 where fl(5.5 - (0.5 - 2^-51)) == 5.0)
    #    and min_width == max_width sharp-spike expansion!
    from decimal import Decimal

    ulp_centers = [
        3.0 - 2.0**-51,
        3.5 - 2.0**-51,
        4.0 - 2.0**-51,
        16.0 - 2.0**-49,
        16.0 + 2.0**-48,
        32.0 - 2.0**-48,
        32.0 + 2.0**-47,
        64.0 - 2.0**-47,
        64.0 + 2.0**-46,
        34.0 - 2.0**-47,
        28.0 - 2.0**-48,
        0.5,
        99.5,
    ]
    for c in ulp_centers:
        for probs in (uniform, None):
            lo, hi, raw_lo, raw_hi = compute_tight_age_interval(c, probs, wide_conf, min_width=2, max_width=5)
            assert 0 <= lo <= hi <= 100
            assert (hi - lo) <= 5, f"ULP width breach at center={c!r}: ({lo}, {hi})"
            assert (raw_hi - raw_lo) <= 5.0, f"Continuous ULP width breach at center={c!r}: ({raw_lo}, {raw_hi})"
            assert (Decimal(raw_hi) - Decimal(raw_lo)) <= Decimal(5)
            assert (_round_half_up_int(raw_hi) - _round_half_up_int(raw_lo)) <= 5

    # Sharp-spike min_width == max_width expansion across power-of-2 binades never overshoots max_width
    for eq_w in (1, 2, 3, 4, 5):
        for exp_base in (2, 4, 8, 16, 32, 64):
            c_ulp = float(exp_base) - math.ulp(float(exp_base - 1))
            spike_c = np.zeros(101, dtype=np.float32)
            spike_c[min(100, max(0, round(c_ulp)))] = 1.0
            lo_e, hi_e, rlo_e, rhi_e = compute_tight_age_interval(
                c_ulp, spike_c, wide_conf, min_width=eq_w, max_width=eq_w
            )
            assert (hi_e - lo_e) <= eq_w
            assert (rhi_e - rlo_e) <= float(eq_w)
            assert (Decimal(rhi_e) - Decimal(rlo_e)) <= Decimal(eq_w)

    # Wide custom quantiles (0.01, 0.99) with narrow Conformal-90 (width 0, 1, 2) stay strictly clamped & <= 5y
    for cw in (0, 1, 2):
        narrow_ci = ConformalInterval(27, 27 + cw, f"27-{27 + cw}y", "18-39", 2.32, 0.25)
        lo_q, hi_q, rlo_q, rhi_q = compute_tight_age_interval(
            27.5, uniform, narrow_ci, lower_q=0.01, upper_q=0.99, min_width=2, max_width=5
        )
        assert narrow_ci.age_lo <= lo_q <= hi_q <= narrow_ci.age_hi
        assert narrow_ci.age_lo <= rlo_q <= rhi_q <= narrow_ci.age_hi
        assert (hi_q - lo_q) <= min(5, cw)

    # 5. Exact equality min_width == max_width (including 0 and 3) & huge valid ints (no OverflowError)
    lo3, hi3, _, _ = compute_tight_age_interval(34.0, uniform, wide_conf, min_width=3, max_width=3)
    assert (hi3 - lo3) == 3
    lo0, hi0, raw_lo0, raw_hi0 = compute_tight_age_interval(34.0, uniform, wide_conf, min_width=0, max_width=0)
    assert lo0 == hi0 == 34
    assert raw_lo0 == raw_hi0 == 34.0
    lo_big, hi_big, _, _ = compute_tight_age_interval(34.0, uniform, wide_conf, min_width=2, max_width=10**400)
    assert 0 <= lo_big <= hi_big <= 100
    lo_big_min, hi_big_min, _, _ = compute_tight_age_interval(
        34.0, uniform, wide_conf, min_width=10**400, max_width=None
    )
    assert (lo_big_min, hi_big_min) == (0, 100)

    # 6. Strict parameter validation rejects invalid min_width / max_width / inverted bounds
    for bad_kwargs in (
        {"max_width": -1},
        {"max_width": True},
        {"max_width": False},
        {"max_width": np.bool_(True)},
        {"max_width": float("nan")},
        {"max_width": float("inf")},
        {"max_width": 4.5},
        {"min_width": -1},
        {"min_width": True},
        {"min_width": np.bool_(False)},
        {"min_width": float("nan")},
        {"min_width": 1.5},
        {"min_width": 4, "max_width": 3},
        {"min_width": 6},  # conflicts with default max_width=5
    ):
        with pytest.raises(ValueError):
            compute_tight_age_interval(28.0, uniform, wide_conf, **bad_kwargs)  # type: ignore[arg-type]


def test_conformal_rejects_boolean_json_and_filters_nonfinite_probs() -> None:
    base_bands = {b: {"cov_90": 3.0} for b, _, _ in CONFORMAL_AGE_BANDS}

    with pytest.raises(ValueError, match="bool"):
        ConformalAgeCalibrator.from_mapping(
            {
                "conformal_std_floor": True,
                "global_normalized_conformal_quantiles": {"cov_90": 3.0},
                "per_age_band_conformal_quantiles": base_bands,
            }
        )

    with pytest.raises(ValueError, match="bool"):
        ConformalAgeCalibrator.from_mapping(
            {
                "conformal_std_floor": 0.25,
                "global_normalized_conformal_quantiles": {"cov_90": True},
                "per_age_band_conformal_quantiles": base_bands,
            }
        )

    bad_bands = dict(base_bands)
    bad_bands["18-39"] = {"cov_90": False}
    with pytest.raises(ValueError, match="bool"):
        ConformalAgeCalibrator.from_mapping(
            {
                "conformal_std_floor": 0.25,
                "global_normalized_conformal_quantiles": {"cov_90": 3.0},
                "per_age_band_conformal_quantiles": bad_bands,
            }
        )

    # Non-finite and negative entries in probs_101 are sanitized cleanly
    dirty = np.zeros(101, dtype=np.float32)
    dirty[28] = 0.8
    dirty[5] = -10.0
    dirty[10] = float("nan")
    dirty[90] = float("inf")
    p23 = integrate_101_to_23_brackets(dirty)
    assert np.all(np.isfinite(p23)) and np.all(p23 >= 0.0)
    assert math.isclose(float(p23.sum()), 1.0, abs_tol=1e-6)
    assert math.isclose(float(p23[8]), 1.0, abs_tol=1e-6)


def test_normalize_bgr_uint8_and_softmax_nonfinite_guard() -> None:
    # 1. Standard uint8 3-ch BGR MUST pass through bit-identically untouched (zero copy!)
    u8 = np.arange(24 * 24 * 3, dtype=np.uint8).reshape(24, 24, 3)
    out_u8 = normalize_bgr_uint8(u8)
    assert out_u8 is u8

    # 2. uint16 >> 8 (no whiteout to 255!)
    u16 = np.full((32, 32, 3), 32768, dtype=np.uint16)
    out_u16 = normalize_bgr_uint8(u16)
    assert out_u16.dtype == np.uint8 and out_u16.shape == (32, 32, 3)
    assert int(out_u16[0, 0, 0]) == 128

    # 3. float32 [0, 1] * 255 (no blackout to 0!)
    f01 = np.full((32, 32, 3), 0.5, dtype=np.float32)
    out_f01 = normalize_bgr_uint8(f01)
    assert out_f01.dtype == np.uint8 and int(out_f01[0, 0, 0]) == 128

    # 4. float32 > 1 clips cleanly to [0, 255]
    f255 = np.array([[[0.0, 128.0, 300.0]]], dtype=np.float32)
    out_f255 = normalize_bgr_uint8(f255)
    assert out_f255.tolist() == [[[0, 128, 255]]]

    # 5. 2D grayscale -> HxWx3 BGR; 4-ch BGRA -> HxWx3 BGR
    gray = np.full((32, 32), 90, dtype=np.uint8)
    out_gray = normalize_bgr_uint8(gray)
    assert out_gray.shape == (32, 32, 3) and int(out_gray[0, 0, 2]) == 90

    bgra = np.full((32, 32, 4), 77, dtype=np.uint8)
    bgra[:, :, 3] = 255
    out_bgra = normalize_bgr_uint8(bgra)
    assert out_bgra.shape == (32, 32, 3) and int(out_bgra[0, 0, 0]) == 77

    # 6. preprocess_aligned_crops preserves mid-gray ~0.0 for uint16 & float32 [0, 1]
    batch = preprocess_aligned_crops([u16, f01, gray, bgra], input_size=224)
    assert batch.shape == (4, 3, 224, 224) and batch.dtype == np.float32
    assert abs(float(batch[0].mean())) < 0.02
    assert abs(float(batch[1].mean())) < 0.02

    # 7. _softmax_rows guards non-finite logits per row
    logits = np.array([[1.0, 2.0, 3.0], [1.0, float("nan"), 2.0], [float("inf"), 0.0, 0.0]], dtype=np.float32)
    probs = _softmax_rows(logits)
    assert np.all(np.isfinite(probs))
    np.testing.assert_allclose(probs.sum(axis=-1), np.ones(3, dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(probs[1], np.full(3, 1.0 / 3.0, dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(probs[2], np.full(3, 1.0 / 3.0, dtype=np.float32), atol=1e-5)


def test_flagship_auto_backend_apple_silicon_vs_x86_policy(monkeypatch, tmp_path) -> None:
    import os
    import platform

    from src.biometrics import estimator as est_mod

    fake_onnx = tmp_path / "chronos_v2_flagship.onnx"
    fake_onnx.write_bytes(b"mock-onnx")
    fake_cal = tmp_path / "chronos_v2_flagship_calibration.json"
    fake_cal.write_text(
        '{"conformal_std_floor": 0.25, '
        '"global_normalized_conformal_quantiles": {"cov_90": 3.17}, '
        '"per_age_band_conformal_quantiles": {'
        '"0-5": {"cov_90": 4.35}, "6-17": {"cov_90": 3.89}, "18-39": {"cov_90": 2.32}, '
        '"40-64": {"cov_90": 3.12}, "65-74": {"cov_90": 4.57}, "75+": {"cov_90": 4.17}}}',
        encoding="utf-8",
    )

    chosen: list[str] = []
    monkeypatch.setattr(FlagshipEstimator, "_has_ort_gpu_provider", staticmethod(lambda: False))
    monkeypatch.setattr(
        FlagshipEstimator,
        "_init_onnxruntime",
        lambda self: (chosen.append("ort"), setattr(self, "backend_name", "onnxruntime:CPUExecutionProvider")),
    )
    monkeypatch.setattr(
        FlagshipEstimator,
        "_init_openvino",
        lambda self: (chosen.append("ov"), setattr(self, "backend_name", "openvino:CPU:f32")),
    )

    # 1. Apple Silicon (macOS arm64) -> ORT CPU with num_threads=min(6, cpu_count), never OpenVINO / CoreML
    monkeypatch.setattr(est_mod.sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    monkeypatch.setattr(os, "cpu_count", lambda: 10)
    est_mac = FlagshipEstimator(
        model_path=fake_onnx,
        calibration_path=fake_cal,
        backend="auto",
        verify_sha256=False,
    )
    assert chosen[-1] == "ort"
    assert est_mac._num_threads == 6

    # 2. Windows x86 -> OpenVINO CPU f32 with num_threads=min(4, cpu_count)
    monkeypatch.setattr(est_mod.sys, "platform", "win32")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    est_win = FlagshipEstimator(
        model_path=fake_onnx,
        calibration_path=fake_cal,
        backend="auto",
        verify_sha256=False,
    )
    assert chosen[-1] == "ov"
    assert est_win._num_threads == 4
