"""
Biometric Estimation Module: Continuous LDL, Sexual Dimorphism & Backbones
===========================================================================
Uses PEP 562 lazy submodule loading for PyTorch-backed modules (`backbone`,
`checkpoint`, `adaptive_training`, `dataset`, `losses`) so direct OpenVINO
`.xml`/`.onnx` edge inference (`EdgeAsyncPipeline` -> `intervals`/`dimorphism`)
never pays the ~350 MiB PyTorch import footprint.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

from .dimorphism import (
    AGE_COHORTS,
    calculate_ethnic_aging_offset,
    calculate_sexual_dimorphism_weight,
    get_cohort_for_age,
)
from .ldl_engine import (
    ContinuousLDLEngine,
    compute_bc_ldl,
    compute_boundary_calibrated_ldl,
    compute_gaussian_ldl,
    compute_laplacian_ldl,
    get_adaptive_sigma,
    wasserstein_emd_loss,
)

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # backbone
    "MODEL_ARCHITECTURE_NAME": (".backbone", "MODEL_ARCHITECTURE_NAME"),
    "PROVENANCE_CHRONOLOGICAL_ID": (".backbone", "PROVENANCE_CHRONOLOGICAL_ID"),
    "PROVENANCE_APPARENT_ID": (".backbone", "PROVENANCE_APPARENT_ID"),
    "PROVENANCE_AGNOSTIC_ID": (".backbone", "PROVENANCE_AGNOSTIC_ID"),
    "PROVENANCE_UNKNOWN_ID": (".backbone", "PROVENANCE_UNKNOWN_ID"),
    "map_provenance_label_to_id": (".backbone", "map_provenance_label_to_id"),
    "soft_bound_log_variance": (".backbone", "soft_bound_log_variance"),
    "BiometricMultiTaskModel": (".backbone", "BiometricMultiTaskModel"),
    "ChronosHybridNetV1Base": (".backbone", "ChronosHybridNetV1Base"),
    "ChronosHybridNetV2Base": (".backbone", "ChronosHybridNetV2Base"),
    "ChronosEdgeCNN": (".backbone", "ChronosEdgeCNN"),
    "ChronosBiometricHybridV1": (".backbone", "ChronosBiometricHybridV1"),
    "ConvNeXtV2BiometricModel": (".backbone", "ConvNeXtV2BiometricModel"),
    "MultiScaleBiometricFusion": (".backbone", "MultiScaleBiometricFusion"),
    "ChronosCrossScaleAttentionBlock": (".backbone", "ChronosCrossScaleAttentionBlock"),
    "EpidermalHighFreqBranch": (".backbone", "EpidermalHighFreqBranch"),
    "ProvenanceDualModeAdapter": (".backbone", "ProvenanceDualModeAdapter"),
    "BlurPool2d": (".backbone", "BlurPool2d"),
    "CoordinateAttention": (".backbone", "CoordinateAttention"),
    "GlobalResponseNorm1d": (".backbone", "GlobalResponseNorm1d"),
    "GlobalResponseNorm2d": (".backbone", "GlobalResponseNorm2d"),
    "PhotometricRetinexStem": (".backbone", "PhotometricRetinexStem"),
    "ConvNeXtV2BiometricHead": (".backbone", "ConvNeXtV2BiometricHead"),
    "MobileNetV4BiometricHead": (".backbone", "MobileNetV4BiometricHead"),
    "save_sharded_checkpoint": (".backbone", "save_sharded_checkpoint"),
    "load_sharded_checkpoint": (".backbone", "load_sharded_checkpoint"),
    "build_model_from_checkpoint": (".backbone", "build_model_from_checkpoint"),
    # checkpoint
    "build_llrd_param_groups": (".checkpoint", "build_llrd_param_groups"),
    "infer_model_config_from_state_dict": (".checkpoint", "infer_model_config_from_state_dict"),
    "resolve_default_biometric_checkpoint": (".checkpoint", "resolve_default_biometric_checkpoint"),
    # adaptive_training
    "AdaptiveOverfittingController": (".adaptive_training", "AdaptiveOverfittingController"),
    "AdaptiveTaskUncertaintyBalancer": (".adaptive_training", "AdaptiveTaskUncertaintyBalancer"),
    "AdaptiveWeightPerturber": (".adaptive_training", "AdaptiveWeightPerturber"),
    "CAGradMultiTaskProjector": (".adaptive_training", "CAGradMultiTaskProjector"),
    "apply_manifold_biometric_mixup": (".adaptive_training", "apply_manifold_biometric_mixup"),
    "compute_balanced_cohort_ita_weights": (".adaptive_training", "compute_balanced_cohort_ita_weights"),
    "compute_dynamic_ema_decay": (".adaptive_training", "compute_dynamic_ema_decay"),
    "measure_task_gradient_cosine": (".adaptive_training", "measure_task_gradient_cosine"),
    # dataset (optional)
    "FaceGoldenDataset": (".dataset", "FaceGoldenDataset"),
    # losses (optional)
    "cramer_distance_loss": (".losses", "cramer_distance_loss"),
    "soft_kl_divergence_loss": (".losses", "soft_kl_divergence_loss"),
    "soft_l1_mae_loss": (".losses", "soft_l1_mae_loss"),
    "compute_lds_age_weights": (".losses", "compute_lds_age_weights"),
    "unimodal_age_distribution_loss": (".losses", "unimodal_age_distribution_loss"),
    "hsic_disentanglement_loss": (".losses", "hsic_disentanglement_loss"),
    "relational_feature_kd_loss": (".losses", "relational_feature_kd_loss"),
    "interval_censored_ordinal_loss": (".losses", "interval_censored_ordinal_loss"),
    "fine_interval_ldl_loss": (".losses", "fine_interval_ldl_loss"),
    "ldl_tikhonov_smoothness_loss": (".losses", "ldl_tikhonov_smoothness_loss"),
    "photometric_consistency_loss": (".losses", "photometric_consistency_loss"),
    "orthogonal_disentanglement_loss": (".losses", "orthogonal_disentanglement_loss"),
    "shift_photometric_consistency_loss": (".losses", "shift_photometric_consistency_loss"),
    "purify_noisy_labels_oof": (".losses", "purify_noisy_labels_oof"),
    "fuse_multi_teacher_predictions": (".losses", "fuse_multi_teacher_predictions"),
    "fuse_multi_teacher_predictions_5gate": (".losses", "fuse_multi_teacher_predictions_5gate"),
    "BiometricDistillationLoss": (".losses", "BiometricDistillationLoss"),
    "masked_dimorphic_bce_loss": (".losses", "masked_dimorphic_bce_loss"),
    "aleatoric_heteroscedastic_loss": (".losses", "aleatoric_heteroscedastic_loss"),
    "CoupledHeteroscedasticLaplaceLoss": (".losses", "CoupledHeteroscedasticLaplaceLoss"),
    "SupervisedContrastiveLoss": (".losses", "SupervisedContrastiveLoss"),
    "UnifiedBiometricLoss": (".losses", "UnifiedBiometricLoss"),
}

__all__ = [
    "calculate_sexual_dimorphism_weight",
    "calculate_ethnic_aging_offset",
    "AGE_COHORTS",
    "get_cohort_for_age",
    "ContinuousLDLEngine",
    "get_adaptive_sigma",
    "compute_gaussian_ldl",
    "compute_boundary_calibrated_ldl",
    "compute_bc_ldl",
    "compute_laplacian_ldl",
    "wasserstein_emd_loss",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
