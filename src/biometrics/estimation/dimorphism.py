"""
Biological Morphometry & Sexual Dimorphism Attenuation
======================================================
1. Life-course craniofacial sexual dimorphism weight:
   - Pre-pubertal children (<12 years): isometric skull development, w_dim in [0.25, 1.0].
   - Adults [12, 65 years]: fully manifested secondary sexual characteristics, w_dim = 1.0.
   - Geriatric population (>65 years): soft tissue convergence and hormonal attenuation, w_dim = 0.85.
2. Ethnic non-linear aging kinetics:
   - East Asian aging cliff at ~48 years.
   - Caucasian epidermal thinning.
   - African melanin preservation.
"""

from __future__ import annotations
import math
from typing import Tuple, Dict


from .intervals import (  # noqa: F401
    FINE_AGE_INTERVALS,
    NUM_FINE_AGE_INTERVALS,
    get_fine_interval_for_age,
    map_bounds_to_fine_interval,
)

AGE_COHORTS = [
    ('0-2', 0, 2),
    ('3-6', 3, 6),
    ('7-12', 7, 12),
    ('13-17', 13, 17),
    ('18-24', 18, 24),
    ('25-34', 25, 34),
    ('35-44', 35, 44),
    ('45-54', 45, 54),
    ('55-64', 55, 64),
    ('65+', 65, 100)
]


def get_cohort_for_age(age: float) -> Tuple[str, int]:
    """Returns (cohort_name, cohort_index) for continuous age in [0, 100]."""
    if math.isnan(float(age)) or math.isinf(float(age)):
        return ('25-34', 5)
    age_clamped = max(0.0, min(100.0, float(age)))
    age_int = int(math.floor(age_clamped + 0.5))
    for idx, (name, low, high) in enumerate(AGE_COHORTS):
        if low <= age_int <= high:
            return name, idx
    return ('65+', 9)



def calculate_sexual_dimorphism_weight(age: float) -> float:
    """
    Computes w_dimorphism in [0.25, 1.0].
    Mitigates spurious correlation learning on pre-pubertal and geriatric faces.
    """
    if age < 0.0:
        return 0.25
    elif age < 12.0:
        # Linear ramp from infant 0.25 to adolescent 1.0
        return float(round(0.25 + (0.75 * (age / 12.0)), 4))
    elif age <= 65.0:
        return 1.0
    else:
        # Geriatric soft-tissue attenuation
        return 0.85


def calculate_ethnic_aging_offset(age: float, ethnicity: str) -> float:
    """
    Computes apparent age visual offset based on ethnic dermis kinetics.
    - East Asian: youthful plateau until ~48 years, followed by sharp cliff.
    - African: melanin protection retains ~2-3 years visual youthfulness.
    - Caucasian: linear photo-aging progression.
    """
    eth = ethnicity.lower()
    if "asian" in eth:
        if age < 48.0:
            return -2.5  # Appears ~2.5 years younger
        else:
            # Post-cliff acceleration
            years_past = age - 48.0
            return float(min(4.0, -2.5 + (0.35 * years_past)))
    elif "black" in eth or "african" in eth:
        return -3.0  # Melanin photoprotection
    elif "caucasian" in eth or "white" in eth:
        if age > 40.0:
            return 1.5   # Solar elastosis progression
        return 0.0
    return 0.0


class FacialDimorphismEngine:
    """
    Extracts scale-invariant craniofacial structural ratios from 5-point landmarks
    normalized by the crop/face box width so unscaled source coordinates never distort ipd.
    """

    @staticmethod
    def extract_structural_ratios(
        landmarks,
        box_width: float = 224.0,
        box_height: float = 224.0,
        face_box=None,
    ) -> Dict[str, float]:
        import numpy as np

        if face_box is not None:
            fb = np.asarray(face_box, dtype=np.float64).ravel()
            if fb.size >= 4:
                bw = abs(float(fb[2] - fb[0])) if fb[2] > fb[0] else float(fb[2])
                bh = abs(float(fb[3] - fb[1])) if fb[3] > fb[1] else float(fb[3])
                if bw > 1.0:
                    box_width = bw
                if bh > 1.0:
                    box_height = bh

        pts = np.asarray(landmarks, dtype=np.float64).reshape(5, 2)
        max_coord = float(np.max(np.abs(pts))) if pts.size > 0 else 0.0
        eff_w = max(float(box_width), max_coord * 1.10, 1.0)
        eff_h = max(float(box_height), max_coord * 1.10, 1.0)

        l_eye, r_eye, nose, l_mouth, r_mouth = pts[0], pts[1], pts[2], pts[3], pts[4]
        raw_ipd = float(np.linalg.norm(r_eye - l_eye))
        ipd_norm = raw_ipd / eff_w

        eye_mid = 0.5 * (l_eye + r_eye)
        mouth_mid = 0.5 * (l_mouth + r_mouth)
        emd = float(np.linalg.norm(mouth_mid - eye_mid))
        emd_norm = emd / eff_h
        mouth_width = float(np.linalg.norm(r_mouth - l_mouth))
        mouth_ipd_ratio = mouth_width / max(raw_ipd, 1e-6)
        fwhr_proxy = raw_ipd / max(emd, 1e-6)
        bilateral_sym = 1.0 - min(
            1.0,
            abs(float(nose[0] - l_eye[0]) - float(r_eye[0] - nose[0])) / max(raw_ipd, 1e-6),
        )
        return {
            "ipd": round(ipd_norm, 4),
            "ipd_norm": round(ipd_norm, 4),
            "ipd_px_224": round(ipd_norm * 224.0, 2),
            "emd_norm": round(emd_norm, 4),
            "mouth_ipd_ratio": round(mouth_ipd_ratio, 4),
            "fwhr_proxy": round(fwhr_proxy, 4),
            "bilateral_symmetry": round(bilateral_sym, 4),
        }

    @staticmethod
    def compute_dimorphism_weight(ratios: Dict[str, float], age: float = 25.0) -> float:
        base_w = calculate_sexual_dimorphism_weight(age)
        sym = float(ratios.get("bilateral_symmetry", 0.9))
        return round(float(max(0.25, min(1.0, base_w * (0.85 + 0.15 * sym)))), 4)


