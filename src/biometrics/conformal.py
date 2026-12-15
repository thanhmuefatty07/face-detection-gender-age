"""
1D `pred_age`-Band Mondrian Conformal-90 Calibration & 23-Bracket Decoder
=========================================================================
Loads the verified Stage-3 calibration JSON (`chronos_v2_flagship_calibration.json`)
with strict RFC-8259 JSON parsing (rejecting NaN/Infinity) and computes exact
1D `pred_age`-band Mondrian 90% prediction intervals:
    sigma = max(std_floor, min(25.0, aleatoric_std))      # std_floor = 0.25, ZERO std inflation
    q_90  = per_age_band_conformal_quantiles[band(pred_age)]["cov_90"]
    age_lo = max(0, round(pred_age - q_90 * sigma))
    age_hi = min(100, round(pred_age + q_90 * sigma))

Also provides the 23 canonical 3-5 year age brackets across [0, 100].
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from .models import resolve_verified_model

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
    age_int = max(0, min(100, int(math.floor(max(0.0, min(100.0, val)) + 0.5))))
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
    out = np.zeros(NUM_FINE_AGE_INTERVALS, dtype=np.float64)
    for idx, (_, lo, hi) in enumerate(FINE_AGE_INTERVALS):
        out[idx] = float(np.sum(arr[lo : hi + 1]))
    total = float(np.sum(out))
    if total > 1e-12:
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
        self.std_floor = float(std_floor)
        if not math.isfinite(self.std_floor) or self.std_floor <= 0.0:
            raise ValueError(f"std_floor must be positive finite, got {std_floor!r}")

        self.global_quantile_90 = float(global_quantile_90)
        if not math.isfinite(self.global_quantile_90) or self.global_quantile_90 <= 0.0:
            raise ValueError(f"global_quantile_90 must be positive finite, got {global_quantile_90!r}")

        cleaned: Dict[str, float] = {}
        for band_name, _, _ in CONFORMAL_AGE_BANDS:
            val = band_quantiles_90.get(band_name)
            if val is not None:
                qf = float(val)
                if not math.isfinite(qf) or qf <= 0.0:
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
        resolved = resolve_verified_model(
            "flagship_calibration",
            model_path=calibration_path,
            models_dir=models_dir,
            verify_sha256=verify_sha256,
        )
        raw_text = resolved.read_text(encoding="utf-8")
        payload = json.loads(raw_text, parse_constant=_reject_nonstandard_json_constant)
        if not isinstance(payload, dict):
            raise ValueError("Calibration JSON root must be an object.")
        return cls.from_mapping(payload)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "ConformalAgeCalibrator":
        cal = payload.get("calibration_report", payload)
        if not isinstance(cal, Mapping):
            raise ValueError("Missing or invalid 'calibration_report' mapping.")

        std_floor = float(cal.get("conformal_std_floor", DEFAULT_STD_FLOOR))
        glob_map = cal.get("global_normalized_conformal_quantiles")
        if not isinstance(glob_map, Mapping) or "cov_90" not in glob_map:
            raise ValueError("Calibration JSON missing 'global_normalized_conformal_quantiles.cov_90'.")
        global_q90 = float(glob_map["cov_90"])

        per_band_raw = cal.get("per_age_band_conformal_quantiles")
        if not isinstance(per_band_raw, Mapping):
            raise ValueError("Calibration JSON missing 'per_age_band_conformal_quantiles'.")

        band_q90: Dict[str, float] = {}
        for band_name, _, _ in CONFORMAL_AGE_BANDS:
            entry = per_band_raw.get(band_name)
            if isinstance(entry, Mapping) and "cov_90" in entry:
                band_q90[band_name] = float(entry["cov_90"])
            elif isinstance(entry, (int, float)):
                band_q90[band_name] = float(entry)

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

        age_lo = max(0, min(100, int(round(age - half_width))))
        age_hi = max(age_lo, min(100, int(round(age + half_width))))
        return ConformalInterval(
            age_lo=age_lo,
            age_hi=age_hi,
            label=f"{age_lo}-{age_hi}y",
            age_band=band,
            quantile_90=q_90,
            sigma=sigma,
        )
