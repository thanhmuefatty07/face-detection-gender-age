"""
Biometric Estimation Module: Continuous LDL, Sexual Dimorphism & Backbones
"""

from .dimorphism import (
    calculate_sexual_dimorphism_weight,
    calculate_ethnic_aging_offset,
    AGE_COHORTS,
    get_cohort_for_age,
)
from .ldl_engine import (
    ContinuousLDLEngine,
    get_adaptive_sigma,
    compute_gaussian_ldl,
    compute_boundary_calibrated_ldl,
    compute_bc_ldl,
    compute_laplacian_ldl,
    wasserstein_emd_loss,
)
from .backbone import (
    MODEL_ARCHITECTURE_NAME,
    BiometricMultiTaskModel,
    ChronosHybridNetV1Base,
    ChronosBiometricHybridV1,
    ConvNeXtV2BiometricModel,
    MultiScaleBiometricFusion,
    ChronosCrossScaleAttentionBlock,
    BlurPool2d,
    CoordinateAttention,
    GlobalResponseNorm1d,
    GlobalResponseNorm2d,
    PhotometricRetinexStem,
    ConvNeXtV2BiometricHead,
    MobileNetV4BiometricHead,
    save_sharded_checkpoint,
    load_sharded_checkpoint,
    build_model_from_checkpoint,
)
from .checkpoint import (
    build_llrd_param_groups,
    infer_model_config_from_state_dict,
    resolve_default_biometric_checkpoint,
)
from .adaptive_training import (
    AdaptiveOverfittingController,
    AdaptiveTaskUncertaintyBalancer,
    AdaptiveWeightPerturber,
    apply_manifold_biometric_mixup,
    compute_balanced_cohort_ita_weights,
    compute_dynamic_ema_decay,
    measure_task_gradient_cosine,
)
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
    "MODEL_ARCHITECTURE_NAME",
    "BiometricMultiTaskModel",
    "ChronosHybridNetV1Base",
    "ChronosBiometricHybridV1",
    "ConvNeXtV2BiometricModel",
    "MultiScaleBiometricFusion",
    "ChronosCrossScaleAttentionBlock",
    "BlurPool2d",
    "CoordinateAttention",
    "GlobalResponseNorm1d",
    "GlobalResponseNorm2d",
    "PhotometricRetinexStem",
    "ConvNeXtV2BiometricHead",
    "MobileNetV4BiometricHead",
    "save_sharded_checkpoint",
    "load_sharded_checkpoint",
    "build_model_from_checkpoint",
    "build_llrd_param_groups",
    "infer_model_config_from_state_dict",
    "resolve_default_biometric_checkpoint",
    "AdaptiveOverfittingController",
    "AdaptiveTaskUncertaintyBalancer",
    "AdaptiveWeightPerturber",
    "apply_manifold_biometric_mixup",
    "compute_balanced_cohort_ita_weights",
    "compute_dynamic_ema_decay",
    "measure_task_gradient_cosine",
]

try:
    from .dataset import FaceGoldenDataset  # noqa: F401
    __all__.append("FaceGoldenDataset")
except Exception:
    pass

try:
    from .losses import (  # noqa: F401
        cramer_distance_loss,
        soft_kl_divergence_loss,
        soft_l1_mae_loss,
        interval_censored_ordinal_loss,
        fine_interval_ldl_loss,
        ldl_tikhonov_smoothness_loss,
        photometric_consistency_loss,
        orthogonal_disentanglement_loss,
        shift_photometric_consistency_loss,
        purify_noisy_labels_oof,
        fuse_multi_teacher_predictions,
        fuse_multi_teacher_predictions_5gate,
        BiometricDistillationLoss,
        masked_dimorphic_bce_loss,
        aleatoric_heteroscedastic_loss,
        CoupledHeteroscedasticLaplaceLoss,
        SupervisedContrastiveLoss,
        UnifiedBiometricLoss,
    )
    __all__.extend([
        "cramer_distance_loss",
        "soft_kl_divergence_loss",
        "soft_l1_mae_loss",
        "interval_censored_ordinal_loss",
        "fine_interval_ldl_loss",
        "ldl_tikhonov_smoothness_loss",
        "photometric_consistency_loss",
        "orthogonal_disentanglement_loss",
        "shift_photometric_consistency_loss",
        "purify_noisy_labels_oof",
        "fuse_multi_teacher_predictions",
        "fuse_multi_teacher_predictions_5gate",
        "BiometricDistillationLoss",
        "masked_dimorphic_bce_loss",
        "aleatoric_heteroscedastic_loss",
        "CoupledHeteroscedasticLaplaceLoss",
        "SupervisedContrastiveLoss",
        "UnifiedBiometricLoss",
    ])
except Exception:
    pass


