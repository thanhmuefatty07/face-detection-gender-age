"""
Tight <=5y IQR, 1D `pred_age`-Band Mondrian Conformal-90 & 23-Bracket Decoder
=============================================================================
Loads the verified Stage-3 calibration JSON (`chronos_v2_flagship_calibration.json`)
with strict RFC-8259 JSON parsing (rejecting NaN/Infinity) and computes exact
1D `pred_age`-band Mondrian 90% prediction intervals:
    sigma = max(std_floor, min(25.0, aleatoric_std))      # std_floor = 0.25, ZERO std inflation
    q_90  = per_age_band_conformal_quantiles[band(pred_age)]["cov_90"]
    age_lo = max(0, round(pred_age - q_90 * sigma))
    age_hi = min(100, round(pred_age + q_90 * sigma))

Also provides:
  - `compute_tight_age_interval()`: default `Tight <=5y` (`[P25, P75]` 50% IQR)
    clamped inside Conformal-90 with `min_width=2` floor and hard `max_width=5` cap.
  - The 23 canonical 3-5 year age brackets partitioning `[0, 100]`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from .models import read_verified_artifact_bytes

# Canonical 6-band Stage-4 verified observable-pred_age Mondrian Conformal bands
CONFORMAL_AGE_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("0-5", 0.0, 6.0),
    ("6-17", 6.0, 18.0),
    ("18-39", 18.0, 40.0),
    ("40-64", 40.0, 65.0),
    ("65-74", 65.0, 75.0),
    ("75+", 75.0, 100.01),
)

# 23 contiguous 3-5 year brackets partitioning [0, 100] without gaps or overlaps
FINE_AGE_INTERVALS: Tuple[Tuple[str, int, int], ...] = (
    ("0-2", 0, 2),
    ("3-5", 3, 5),
    ("6-8", 6, 8),
    ("9-11", 9, 11),
    ("12-14", 12, 14),
    ("15-17", 15, 17),
    ("18-21", 18, 21),
    ("22-25", 22, 25),
    ("26-30", 26, 30),
    ("31-35", 31, 35),
    ("36-40", 36, 40),
    ("41-45", 41, 45),
    ("46-50", 46, 50),
    ("51-55", 51, 55),
    ("56-60", 56, 60),
    ("61-65", 61, 65),
    ("66-70", 66, 70),
    ("71-75", 71, 75),
    ("76-80", 76, 80),
    ("81-85", 81, 85),
    ("86-90", 86, 90),
    ("91-95", 91, 95),
    ("96-100", 96, 100),
)

NUM_FINE_AGE_INTERVALS: int = len(FINE_AGE_INTERVALS)
DEFAULT_STD_FLOOR: float = 0.25


def _reject_nonstandard_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected in calibration file: {token!r}")


def _round_half_up_int(val: float) -> int:
    """Consistent round-half-up to nearest integer (avoids banker's rounding drift)."""
    return int(math.floor(float(val) + 0.5))


def _strict_float(val: Any, name: str) -> float:
    """Converts numeric value to finite float, strictly rejecting JSON booleans."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a numeric float (not bool), got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return out


def _validate_non_negative_int(val: Any, name: str) -> int:
    """Validates a non-negative finite integer parameter, strictly rejecting booleans."""
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    if isinstance(val, (int, np.integer)):
        ival = int(val)
        if ival < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
        return ival
    if not isinstance(val, (float, np.floating)):
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or not fval.is_integer() or int(fval) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return int(fval)


def _exceeds_width(lo: float, hi: float, max_w_f: float) -> bool:
    """Exact IEEE-754 float64 test for real-number `hi - lo > max_w_f` via Sterbenz's Lemma."""
    return (hi - lo) > max_w_f or (hi - max_w_f) > lo


def _normal_quantile(p: float) -> float:
    """Pure-stdlib Acklam rational approximation of the standard normal inverse CDF."""
    q = max(1e-9, min(1.0 - 1e-9, float(p)))
    if abs(q - 0.5) < 1e-12:
        return 0.0
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if q < plow:
        r = math.sqrt(-2.0 * math.log(q))
        return (((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / (
            (((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1.0
        )
    if q > phigh:
        r = math.sqrt(-2.0 * math.log(1.0 - q))
        return -(((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / (
            (((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1.0
        )
    r = q - 0.5
    s = r * r
    return (
        (((((a[0] * s + a[1]) * s + a[2]) * s + a[3]) * s + a[4]) * s + a[5])
        * r
        / (((((b[0] * s + b[1]) * s + b[2]) * s + b[3]) * s + b[4]) * s + 1.0)
    )


def _enforce_min_width(
    lo: int,
    hi: int,
    center: float,
    min_width: int,
    bound_lo: int,
    bound_hi: int,
) -> Tuple[int, int]:
    """
    Expands integer interval `[lo, hi]` symmetrically around `center` until
    `hi - lo >= min(min_width, bound_hi - bound_lo)`, strictly clamped inside `[bound_lo, bound_hi]`.
    """
    b_lo = max(0, min(100, int(bound_lo)))
    b_hi = max(b_lo, min(100, int(bound_hi)))
    cur_lo = max(b_lo, min(b_hi, int(lo)))
    cur_hi = max(cur_lo, min(b_hi, int(hi)))
    target_w = min(max(0, int(min_width)), b_hi - b_lo)

    while (cur_hi - cur_lo) < target_w:
        can_lo = cur_lo > b_lo
        can_hi = cur_hi < b_hi
        if not can_lo and not can_hi:
            break
        if can_lo and can_hi:
            if (center - float(cur_lo)) <= (float(cur_hi) - center):
                cur_lo -= 1
            else:
                cur_hi += 1
        elif can_lo:
            cur_lo -= 1
        else:
            cur_hi += 1
    return cur_lo, cur_hi


def _enforce_max_width(
    lo: int,
    hi: int,
    center: float,
    max_width: int,
    bound_lo: int,
    bound_hi: int,
) -> Tuple[int, int]:
    """
    Shrinks integer interval `[lo, hi]` toward `center` until `hi - lo <= max_width`,
    strictly preserving `[bound_lo, bound_hi]`.
    """
    b_lo = max(0, min(100, int(bound_lo)))
    b_hi = max(b_lo, min(100, int(bound_hi)))
    cur_lo = max(b_lo, min(b_hi, int(lo)))
    cur_hi = max(cur_lo, min(b_hi, int(hi)))
    cap = max(0, int(max_width))

    while (cur_hi - cur_lo) > cap:
        if (center - float(cur_lo)) >= (float(cur_hi) - center):
            cur_lo += 1
        else:
            cur_hi -= 1
    return cur_lo, cur_hi


def _interpolate_cdf_quantile(cdf: np.ndarray, q: float) -> float:
    """Linearly interpolates continuous quantile `q in [0, 1]` on a 101-bin age CDF."""
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = max(0, min(100, idx))
    prev_cdf = float(cdf[idx - 1]) if idx > 0 else 0.0
    bin_mass = float(cdf[idx]) - prev_cdf
    frac = (q - prev_cdf) / bin_mass if bin_mass > 1e-12 else 0.5
    frac = max(0.0, min(1.0, frac))
    return max(0.0, min(100.0, (float(idx) - 0.5) + frac))


def compute_tight_age_interval(
    expected_age: float,
    probs_101: Optional[np.ndarray],
    conformal_interval: "ConformalInterval",
    lower_q: float = 0.25,
    upper_q: float = 0.75,
    min_width: int = 2,
    max_width: Optional[int] = 5,
) -> Tuple[int, int, float, float]:
    """
    Computes a tight `<=5y` 50% IQR (`[P25, P75]`) continuous-CDF age interval from calibrated
    101-bin age probabilities, strictly clamped within `conformal_interval` (`[age_lo, age_hi]`),
    enforcing a minimum display width (`min_width=2`, bounded by Conformal-90 width) and a hard
    maximum width cap (`max_width=5` by default; pass `None` for uncapped Conformal-90 clamping).

    Returns:
        `(lo_int, hi_int, raw_lo_f, raw_hi_f)` where `raw_lo_f`/`raw_hi_f` are continuous
        clamped quantile endpoints suitable for flicker-free hysteresis latching.
    """
    age = float(expected_age)
    if not math.isfinite(age):
        raise ValueError(f"expected_age must be finite, got {expected_age!r}")
    age = max(0.0, min(100.0, age))

    lq = float(lower_q)
    uq = float(upper_q)
    if not (math.isfinite(lq) and math.isfinite(uq) and 0.0 <= lq < uq <= 1.0):
        raise ValueError(f"Invalid quantiles: lower_q={lower_q!r}, upper_q={upper_q!r}")

    min_w = _validate_non_negative_int(min_width, "min_width")
    max_w: Optional[int] = None
    if max_width is not None:
        max_w = _validate_non_negative_int(max_width, "max_width")
        if max_w < min_w:
            raise ValueError(f"max_width ({max_w}) must be >= min_width ({min_w})")

    c_lo = max(0, min(100, int(conformal_interval.age_lo)))
    c_hi = max(c_lo, min(100, int(conformal_interval.age_hi)))

    raw_lo_f: Optional[float] = None
    raw_hi_f: Optional[float] = None
    if probs_101 is not None:
        arr = np.asarray(probs_101, dtype=np.float64).reshape(-1)
        if arr.shape[0] == 101:
            clean = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
            max_val = float(np.max(clean))
            if math.isfinite(max_val) and max_val > 0.0:
                scaled = clean / max_val
                total = float(np.sum(scaled))
                if math.isfinite(total) and total > 1e-12:
                    norm_p = scaled / total
                    cdf = np.cumsum(norm_p)
                    cdf[-1] = 1.0
                    raw_lo_f = _interpolate_cdf_quantile(cdf, lq)
                    raw_hi_f = _interpolate_cdf_quantile(cdf, uq)

    if raw_lo_f is None or raw_hi_f is None:
        # Safe Gaussian fallback when 101-bin distribution is absent or invalid
        z_lo = _normal_quantile(lq)
        z_hi = _normal_quantile(uq)
        raw_sigma = float(conformal_interval.sigma)
        if not math.isfinite(raw_sigma) or raw_sigma < 0.0:
            raw_sigma = DEFAULT_STD_FLOOR
        sigma = max(DEFAULT_STD_FLOOR, min(25.0, raw_sigma))
        raw_lo_f = age + z_lo * sigma
        raw_hi_f = age + z_hi * sigma

    # Clamp strictly inside Conformal-90 bounds (never wider than Conformal-90 on OOD/bimodal inputs)
    raw_lo_f = max(float(c_lo), min(float(c_hi), float(raw_lo_f)))
    raw_hi_f = max(raw_lo_f, min(float(c_hi), float(raw_hi_f)))

    # Keep continuous endpoints consistent with [min_width, max_width] so downstream hysteresis
    # deadbands remain continuous, symmetric, and flicker-free across sharp and wide distributions.
    target_min_w_f = float(min(min_w, c_hi - c_lo))
    max_w_f: Optional[float] = float(min(max_w, 100)) if max_w is not None else None
    center = max(float(c_lo), min(float(c_hi), age))

    if max_w_f is not None and _exceeds_width(raw_lo_f, raw_hi_f, max_w_f):
        center = max(raw_lo_f, min(raw_hi_f, age))
        half_w = 0.5 * max_w_f
        eff_lo = max(raw_lo_f, center - half_w)
        eff_hi = min(raw_hi_f, center + half_w)
        if (eff_hi - eff_lo) < max_w_f:
            if eff_lo == raw_lo_f:
                eff_hi = min(raw_hi_f, eff_lo + max_w_f)
            else:
                eff_lo = max(raw_lo_f, eff_hi - max_w_f)
        raw_lo_f = max(float(c_lo), min(float(c_hi), eff_lo))
        raw_hi_f = max(raw_lo_f, min(float(c_hi), eff_hi))
    elif (raw_hi_f - raw_lo_f) < target_min_w_f:
        half_w = 0.5 * target_min_w_f
        eff_lo = center - half_w
        eff_hi = center + half_w
        if eff_lo < float(c_lo):
            eff_hi = min(float(c_hi), eff_hi + (float(c_lo) - eff_lo))
            eff_lo = float(c_lo)
        if eff_hi > float(c_hi):
            eff_lo = max(float(c_lo), eff_lo - (eff_hi - float(c_hi)))
            eff_hi = float(c_hi)
        raw_lo_f, raw_hi_f = eff_lo, eff_hi

    # Unified exact float64 ULP overshoot guard covering BOTH cap and min_width-expansion branches
    # (power-of-2 binade boundaries 2, 4, 8, 16, 32, 64 and sub-ULP subtraction cancellation).
    if max_w_f is not None and _exceeds_width(raw_lo_f, raw_hi_f, max_w_f):
        if (center - raw_lo_f) >= (raw_hi_f - center):
            raw_lo_f = max(float(c_lo), min(raw_hi_f, raw_hi_f - max_w_f))
            while _exceeds_width(raw_lo_f, raw_hi_f, max_w_f):
                raw_lo_f = math.nextafter(raw_lo_f, raw_hi_f)
        else:
            raw_hi_f = min(float(c_hi), max(raw_lo_f, raw_lo_f + max_w_f))
            while _exceeds_width(raw_lo_f, raw_hi_f, max_w_f):
                raw_hi_f = math.nextafter(raw_hi_f, raw_lo_f)

    lo_int = max(c_lo, min(c_hi, _round_half_up_int(raw_lo_f)))
    hi_int = max(lo_int, min(c_hi, _round_half_up_int(raw_hi_f)))
    lo_int, hi_int = _enforce_min_width(
        lo_int,
        hi_int,
        center=age,
        min_width=min_w,
        bound_lo=c_lo,
        bound_hi=c_hi,
    )
    if max_w is not None:
        lo_int, hi_int = _enforce_max_width(
            lo_int,
            hi_int,
            center=0.5 * (raw_lo_f + raw_hi_f),
            max_width=max_w,
            bound_lo=c_lo,
            bound_hi=c_hi,
        )
    return lo_int, hi_int, raw_lo_f, raw_hi_f


def get_conformal_age_band(pred_age: float) -> str:
    """Maps continuous `pred_age` to its half-open canonical 6-band Mondrian conformal stratum."""
    age = float(pred_age)
    if not math.isfinite(age):
        raise ValueError(f"pred_age must be finite, got {pred_age!r}")
    for name, lo, hi in CONFORMAL_AGE_BANDS:
        if lo <= age < hi:
            return name
    return "75+" if age >= 75.0 else "0-5"


def get_fine_interval_for_age(age: float) -> Tuple[str, int, int, int]:
    """Maps scalar age in [0, 100] to `(bracket_name, bracket_index, low, high)`."""
    val = float(age)
    if not math.isfinite(val):
        raise ValueError(f"age must be finite, got {age!r}")
    age_int = max(0, min(100, _round_half_up_int(max(0.0, min(100.0, val)))))
    for idx, (name, lo, hi) in enumerate(FINE_AGE_INTERVALS):
        if lo <= age_int <= hi:
            return name, idx, lo, hi
    name, lo, hi = FINE_AGE_INTERVALS[-1]
    return name, NUM_FINE_AGE_INTERVALS - 1, lo, hi


def integrate_101_to_23_brackets(probs_101: np.ndarray) -> np.ndarray:
    """Integrates a 101-bin age probability distribution into the 23 fine 3-5 year brackets."""
    arr = np.asarray(probs_101, dtype=np.float64).reshape(-1)
    if arr.shape[0] != 101:
        raise ValueError(f"Expected 101-bin age distribution, got shape {arr.shape}")
    clean = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0)
    max_val = float(np.max(clean))
    if math.isfinite(max_val) and max_val > 0.0:
        clean = clean / max_val
    out = np.zeros(NUM_FINE_AGE_INTERVALS, dtype=np.float64)
    for idx, (_, lo, hi) in enumerate(FINE_AGE_INTERVALS):
        out[idx] = float(np.sum(clean[lo : hi + 1]))
    total = float(np.sum(out))
    if math.isfinite(total) and total > 1e-12:
        out /= total
    else:
        out[:] = 1.0 / float(NUM_FINE_AGE_INTERVALS)
    return out.astype(np.float32)


def decode_age_bracket_23(
    expected_age: float,
    probs_101: Optional[np.ndarray] = None,
    interval_logits_23: Optional[np.ndarray] = None,
) -> Tuple[str, int, float, np.ndarray]:
    """
    Decodes the 23-bracket label and confidence from calibrated 101-bin age probabilities
    (or ONNX `age_interval_logits` when `probs_101` is not provided).
    """
    if probs_101 is not None:
        probs_23 = integrate_101_to_23_brackets(probs_101)
    elif interval_logits_23 is not None:
        logits = np.asarray(interval_logits_23, dtype=np.float64).reshape(-1)
        if logits.shape[0] != NUM_FINE_AGE_INTERVALS:
            raise ValueError(f"Expected 23 interval logits, got shape {logits.shape}")
        if not np.all(np.isfinite(logits)):
            probs_23 = np.full(NUM_FINE_AGE_INTERVALS, 1.0 / float(NUM_FINE_AGE_INTERVALS), dtype=np.float32)
        else:
            shifted = logits - float(np.max(logits))
            exps = np.exp(shifted)
            probs_23 = (exps / max(float(np.sum(exps)), 1e-12)).astype(np.float32)
    else:
        probs_23 = np.zeros(NUM_FINE_AGE_INTERVALS, dtype=np.float32)
        _, idx_fallback, _, _ = get_fine_interval_for_age(expected_age)
        probs_23[idx_fallback] = 1.0

    name, idx, _, _ = get_fine_interval_for_age(expected_age)
    conf = float(probs_23[idx])
    return name, idx, conf, probs_23


@dataclass(frozen=True)
class ConformalInterval:
    """Calibrated 90% conformal age prediction interval."""

    age_lo: int
    age_hi: int
    label: str
    age_band: str
    quantile_90: float
    sigma: float


class ConformalAgeCalibrator:
    """
    1D `pred_age`-band Mondrian Conformal-90 calibrator backed by the verified
    Stage-3 calibration JSON (`chronos_v2_flagship_calibration.json`).
    """

    def __init__(
        self,
        band_quantiles_90: Mapping[str, float],
        global_quantile_90: float,
        std_floor: float = DEFAULT_STD_FLOOR,
    ) -> None:
        self.std_floor = _strict_float(std_floor, "std_floor")
        if self.std_floor <= 0.0:
            raise ValueError(f"std_floor must be positive finite, got {std_floor!r}")

        self.global_quantile_90 = _strict_float(global_quantile_90, "global_quantile_90")
        if self.global_quantile_90 <= 0.0:
            raise ValueError(f"global_quantile_90 must be positive finite, got {global_quantile_90!r}")

        cleaned: Dict[str, float] = {}
        for band_name, _, _ in CONFORMAL_AGE_BANDS:
            val = band_quantiles_90.get(band_name)
            if val is not None:
                qf = _strict_float(val, f"band_quantiles_90[{band_name!r}]")
                if qf <= 0.0:
                    raise ValueError(f"Invalid conformal quantile for band {band_name!r}: {val!r}")
                cleaned[band_name] = qf
        self.band_quantiles_90: Dict[str, float] = cleaned

    @classmethod
    def from_json_file(
        cls,
        calibration_path: Optional[str | Path] = None,
        models_dir: Optional[str | Path] = None,
        verify_sha256: bool = True,
    ) -> "ConformalAgeCalibrator":
        _, raw_bytes = read_verified_artifact_bytes(
            "flagship_calibration",
            model_path=calibration_path,
            models_dir=models_dir,
            verify_sha256=verify_sha256,
        )
        raw_text = raw_bytes.decode("utf-8")
        payload = json.loads(raw_text, parse_constant=_reject_nonstandard_json_constant)
        if not isinstance(payload, dict):
            raise ValueError("Calibration JSON root must be an object.")
        return cls.from_mapping(payload)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ConformalAgeCalibrator":
        cal = payload.get("calibration_report", payload)
        if not isinstance(cal, Mapping):
            raise ValueError("Missing or invalid 'calibration_report' mapping.")

        raw_floor = cal.get("conformal_std_floor", DEFAULT_STD_FLOOR)
        std_floor = _strict_float(raw_floor, "conformal_std_floor")
        glob_map = cal.get("global_normalized_conformal_quantiles")
        if not isinstance(glob_map, Mapping) or "cov_90" not in glob_map:
            raise ValueError("Calibration JSON missing 'global_normalized_conformal_quantiles.cov_90'.")
        global_q90 = _strict_float(glob_map["cov_90"], "global_normalized_conformal_quantiles.cov_90")

        per_band_raw = cal.get("per_age_band_conformal_quantiles")
        if not isinstance(per_band_raw, Mapping):
            raise ValueError("Calibration JSON missing 'per_age_band_conformal_quantiles'.")

        band_q90: Dict[str, float] = {}
        for band_name, _, _ in CONFORMAL_AGE_BANDS:
            entry = per_band_raw.get(band_name)
            if isinstance(entry, Mapping) and "cov_90" in entry:
                band_q90[band_name] = _strict_float(entry["cov_90"], f"per_age_band_conformal_quantiles[{band_name!r}].cov_90")
            elif isinstance(entry, (int, float)) and not isinstance(entry, bool):
                band_q90[band_name] = _strict_float(entry, f"per_age_band_conformal_quantiles[{band_name!r}]")
            elif isinstance(entry, bool):
                raise ValueError(f"Boolean value rejected for conformal band {band_name!r}: {entry!r}")

        if len(band_q90) < len(CONFORMAL_AGE_BANDS):
            missing = [b for b, _, _ in CONFORMAL_AGE_BANDS if b not in band_q90]
            raise ValueError(f"Calibration JSON missing canonical conformal bands: {missing}")

        return cls(
            band_quantiles_90=band_q90,
            global_quantile_90=global_q90,
            std_floor=std_floor,
        )

    def quantile_for_age(self, pred_age: float) -> Tuple[str, float]:
        band = get_conformal_age_band(pred_age)
        return band, float(self.band_quantiles_90.get(band, self.global_quantile_90))

    def predict_interval(
        self,
        pred_age: float,
        log_variance: Optional[float] = None,
        aleatoric_std: Optional[float] = None,
    ) -> ConformalInterval:
        """
        Computes exact 1D `pred_age`-band Mondrian Conformal-90 range without any std inflation.
        Provide either `aleatoric_std` or `log_variance` (`exp(0.5 * log_variance)`).
        """
        age = float(pred_age)
        if not math.isfinite(age):
            raise ValueError(f"pred_age must be finite, got {pred_age!r}")
        age = max(0.0, min(100.0, age))

        if aleatoric_std is not None:
            raw_sigma = float(aleatoric_std)
        elif log_variance is not None:
            lv = float(log_variance)
            if not math.isfinite(lv):
                raise ValueError(f"log_variance must be finite, got {log_variance!r}")
            raw_sigma = math.exp(0.5 * max(-6.0, min(5.0, lv)))
        else:
            raise ValueError("Either aleatoric_std or log_variance must be provided.")

        if not math.isfinite(raw_sigma) or raw_sigma < 0.0:
            raise ValueError(f"aleatoric_std must be non-negative finite, got {raw_sigma!r}")

        sigma = max(self.std_floor, min(25.0, raw_sigma))
        band, q_90 = self.quantile_for_age(age)
        half_width = q_90 * sigma

        age_lo = max(0, min(100, _round_half_up_int(age - half_width)))
        age_hi = max(age_lo, min(100, _round_half_up_int(age + half_width)))
        return ConformalInterval(
            age_lo=age_lo,
            age_hi=age_hi,
            label=f"{age_lo}-{age_hi}y",
            age_band=band,
            quantile_90=q_90,
            sigma=sigma,
        )
