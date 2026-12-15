"""
CHRONOS-HybridNet V2 Flagship + SCRFD-10G Torch-Free Biometric Runtime
======================================================================
Minimal public API for face detection, exact REF_224 alignment, calibrated
Conformal-90 age-range + gender estimation, and 128-D Re-ID tracking.
"""

from .conformal import (
    CONFORMAL_AGE_BANDS,
    FINE_AGE_INTERVALS,
    ConformalAgeCalibrator,
    ConformalInterval,
    compute_tight_age_interval,
    decode_age_bracket_23,
    get_conformal_age_band,
    get_fine_interval_for_age,
)
from .estimator import FlagshipEstimator
from .geometry import (
    ARCFACE_CANONICAL_112,
    ARCFACE_CANONICAL_224,
    OneEuroLandmarkFilter,
    align_face_224,
    estimate_head_pose,
    normalize_bgr_uint8,
    umeyama_similarity_transform,
)
from .models import (
    DEFAULT_MODELS_DIR,
    MODEL_REGISTRY,
    ModelArtifactSpec,
    ModelIntegrityError,
    ModelMissingError,
    compute_sha256,
    resolve_verified_model,
    verify_all_models,
)
from .pipeline import AsyncBiometricPipeline, BiometricPipeline, draw_range_hud
from .scrfd import SCRFDDetector, letterbox_640, vectorized_nms
from .tracker import ByteTracker, STrack, TargetLocker, TrackDetection
from .types import (
    VALID_AGE_DISPLAY_MODES,
    BiometricEstimate,
    BoundingBox,
    FaceDetection,
    HeadPose,
    TrackedFace,
)

__all__ = [
    "ARCFACE_CANONICAL_112",
    "ARCFACE_CANONICAL_224",
    "AsyncBiometricPipeline",
    "BiometricEstimate",
    "BiometricPipeline",
    "BoundingBox",
    "ByteTracker",
    "CONFORMAL_AGE_BANDS",
    "ConformalAgeCalibrator",
    "ConformalInterval",
    "DEFAULT_MODELS_DIR",
    "FINE_AGE_INTERVALS",
    "FaceDetection",
    "FlagshipEstimator",
    "HeadPose",
    "MODEL_REGISTRY",
    "ModelArtifactSpec",
    "ModelIntegrityError",
    "ModelMissingError",
    "OneEuroLandmarkFilter",
    "SCRFDDetector",
    "STrack",
    "TargetLocker",
    "TrackDetection",
    "TrackedFace",
    "VALID_AGE_DISPLAY_MODES",
    "align_face_224",
    "compute_sha256",
    "compute_tight_age_interval",
    "decode_age_bracket_23",
    "draw_range_hud",
    "estimate_head_pose",
    "get_conformal_age_band",
    "get_fine_interval_for_age",
    "letterbox_640",
    "normalize_bgr_uint8",
    "resolve_verified_model",
    "umeyama_similarity_transform",
    "vectorized_nms",
    "verify_all_models",
]
