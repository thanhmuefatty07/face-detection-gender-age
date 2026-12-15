"""
Biometric Data Structures (Torch-Free)
======================================
Minimal strongly-typed dataclasses shared across SCRFD-10G detection,
REF_224 alignment, Flagship V2 estimation, Conformal-90 calibration,
ByteTrack 128-D Re-ID tracking, and Range-Only HUD/CLI outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned facial bounding box in original frame pixel coordinates (xyxy)."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0

    @property
    def x(self) -> float:
        return self.x1

    @property
    def y(self) -> float:
        return self.y1

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    def to_xyxy(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def to_xywh(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.width, self.height)

    def to_dict(self) -> Dict[str, float]:
        return {
            "x1": round(float(self.x1), 2),
            "y1": round(float(self.y1), 2),
            "x2": round(float(self.x2), 2),
            "y2": round(float(self.y2), 2),
            "width": round(float(self.width), 2),
            "height": round(float(self.height), 2),
            "score": round(float(self.score), 4),
        }


@dataclass(frozen=True)
class HeadPose:
    """Fast 5-point geometric head pose angles in degrees."""

    yaw: float
    pitch: float
    roll: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "yaw": round(float(self.yaw), 2),
            "pitch": round(float(self.pitch), 2),
            "roll": round(float(self.roll), 2),
        }


@dataclass
class FaceDetection:
    """Detected face with xyxy bounding box and 5-point facial landmarks."""

    bbox: BoundingBox
    landmarks: np.ndarray  # shape (5, 2), dtype float32
    score: float
    pose: Optional[HeadPose] = None

    def __post_init__(self) -> None:
        pts = np.asarray(self.landmarks, dtype=np.float32)
        if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
            raise ValueError(f"landmarks must be finite array of shape (5, 2), got {pts.shape}")
        self.landmarks = pts


@dataclass
class BiometricEstimate:
    """Calibrated CHRONOS-HybridNet V2 Flagship biometric output."""

    age_expected: float
    age_range_90: Tuple[int, int]
    age_range_label: str
    age_bracket_23: str
    age_bracket_index: int
    age_bracket_confidence: float
    age_band_conformal: str
    aleatoric_std: float
    conformal_quantile_90: float
    gender: str  # "Female" or "Male"
    gender_confidence: float  # P(predicted_gender) in [0.5, 1.0]
    female_probability: float  # P(Female) in [0.0, 1.0]
    gender_logit: float
    reid_embedding: np.ndarray  # (128,) L2-normalized float32
    age_probs_101: Optional[np.ndarray] = None
    age_interval_probs_23: Optional[np.ndarray] = None

    def hud_label(self) -> str:
        """Range-ONLY visual HUD label (e.g. '22-34y | Female 99%')."""
        pct = int(round(float(np.clip(self.gender_confidence, 0.0, 1.0)) * 100.0))
        return f"{self.age_range_label} | {self.gender} {pct}%"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "age_range_90": [int(self.age_range_90[0]), int(self.age_range_90[1])],
            "age_range_label": self.age_range_label,
            "age_bracket_23": self.age_bracket_23,
            "age_bracket_confidence": round(float(self.age_bracket_confidence), 4),
            "age_band_conformal": self.age_band_conformal,
            "gender": self.gender,
            "gender_confidence": round(float(self.gender_confidence), 4),
            "female_probability": round(float(self.female_probability), 4),
            "age_expected": round(float(self.age_expected), 2),
            "aleatoric_std": round(float(self.aleatoric_std), 4),
            "conformal_quantile_90": round(float(self.conformal_quantile_90), 4),
        }


@dataclass
class TrackedFace:
    """Tracked or single-image face pairing spatial geometry with calibrated biometrics."""

    track_id: int
    bbox: BoundingBox
    landmarks: np.ndarray
    score: float
    pose: HeadPose
    estimate: Optional[BiometricEstimate] = None
    hud_label: str = ""
    is_locked: bool = False
    frames_observed: int = 1

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "track_id": int(self.track_id),
            "bbox": self.bbox.to_dict(),
            "landmarks": [[round(float(x), 2), round(float(y), 2)] for x, y in self.landmarks.tolist()],
            "pose": self.pose.to_dict(),
            "hud_label": self.hud_label,
            "is_locked": bool(self.is_locked),
            "frames_observed": int(self.frames_observed),
        }
        if self.estimate is not None:
            payload.update(self.estimate.to_dict())
        return payload
