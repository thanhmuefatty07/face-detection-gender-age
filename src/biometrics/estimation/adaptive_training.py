"""
Self-Adaptive Anti-Overfitting Training & Multi-Task Optimization Engine
========================================================================
Provides independent, mathematically grounded training algorithms that prevent
overfitting on high-capacity models (e.g. CHRONOS-HybridNet V1-Base ~97.3M) even
without relying solely on teacher distillation:

1. `AdaptiveOverfittingController`:
   Closed-loop generalization monitor that inspects validation composite score,
   train-val divergence slope, and plateau counts to dynamically tighten regularization
   (LR decay, weight-decay escalation, drop-path ramp, Mixup boost), trigger Pass-1 ->
   Pass-2 Born-Again transition on plateau, and trigger rollback on sudden val spikes.
2. `AdaptiveTaskUncertaintyBalancer`:
   Bounded Kendall-Gal homoscedastic log-precision multi-task loss auto-balancing across
   Age, Gender, Re-ID, and Orthogonal Disentanglement + multi-task gradient cosine audit.
3. `AdaptiveWeightPerturber`:
   Scale-invariant Sharpness-Aware Weight Perturbation (AWP/SAM) that explicitly drives
   weights into flat loss basins (lower Hessian trace -> smaller generalization gap).
4. `apply_manifold_biometric_mixup`:
   Continuous manifold Mixup blending images AND 101-bin LDL / 23-bracket / soft gender /
   soft teacher distributions while cleanly masking identity-specific losses.
5. `compute_dynamic_ema_decay`:
   Smoothly ramps EMA decay from 0.990 (fast early tracking) to 0.9985 (late flat-basin SWA).
6. `compute_balanced_cohort_ita_weights`:
   Bounded inverse-sqrt frequency stratification across age cohorts x ITA skin-tone groups.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


class AdaptiveTaskUncertaintyBalancer(nn.Module):
    """
    Bounded Kendall-Gal Homoscedastic Task Uncertainty Balancer.
    Learns per-task log-variances s_t in [min_log_var, max_log_var] so:
        L_total = sum_t [ 0.5 * exp(-s_t) * L_t + 0.5 * s_t ] + base_offset
    Bounded clamping prevents any task from collapsing to zero weight or exploding.
    """

    def __init__(
        self,
        task_names: Sequence[str] = ("age", "gender", "reid", "orth"),
        min_log_var: float = -1.2,
        max_log_var: float = 1.2,
    ):
        super().__init__()
        self.task_names = tuple(str(t) for t in task_names)
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.log_vars = nn.ParameterDict(
            {t: nn.Parameter(torch.zeros(1, dtype=torch.float32)) for t in self.task_names}
        )

    def forward(self, task_losses: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        total: Optional[torch.Tensor] = None
        weights_log: Dict[str, float] = {}
        for name, loss_val in task_losses.items():
            lv = loss_val.float()
            if name in self.log_vars:
                s = torch.clamp(self.log_vars[name].float(), self.min_log_var, self.max_log_var).squeeze(0)
                precision = torch.exp(-s)
                # Keep positive floor offset (+0.5 * max_log_var) so total remains cleanly positive
                term = precision * lv + 0.5 * (s - self.min_log_var)
                weights_log[f"task_prec_{name}"] = round(float(precision.detach().item()), 4)
            else:
                term = lv
            total = term if total is None else (total + term)

        if total is None:
            zero = torch.tensor(0.0, dtype=torch.float32)
            return zero, weights_log
        return total, weights_log


def measure_task_gradient_cosine(
    loss_a: torch.Tensor,
    loss_b: torch.Tensor,
    shared_params: Sequence[nn.Parameter],
) -> float:
    """
    Computes cosine similarity cos(g_a, g_b) between two task losses wrt shared parameters.
    Negative values indicate destructive gradient conflict; values near 0 indicate clean
    orthogonal task subspaces. Does not accumulate into `.grad`.
    """
    params = [p for p in shared_params if p.requires_grad]
    if not params:
        return 0.0
    ga = torch.autograd.grad(loss_a, params, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(loss_b, params, retain_graph=True, allow_unused=True)
    dot = 0.0
    na2 = 0.0
    nb2 = 0.0
    for a, b in zip(ga, gb):
        if a is None or b is None:
            continue
        af = a.detach().float().reshape(-1)
        bf = b.detach().float().reshape(-1)
        dot += float(torch.dot(af, bf).item())
        na2 += float(torch.dot(af, af).item())
        nb2 += float(torch.dot(bf, bf).item())
    denom = math.sqrt(max(na2, 1e-18) * max(nb2, 1e-18))
    if denom <= 1e-12:
        return 0.0
    return float(max(-1.0, min(1.0, dot / denom)))


class AdaptiveWeightPerturber:
    """
    Scale-Invariant Sharpness-Aware Weight Perturbation (AWP / ASAM, Kwon et al., ICML 2021).
    Perturbs eligible 2D/4D floating-point weights along the normalized scale-invariant ascent direction:
        delta_w = rho * (|w| + eps)^2 * g / ||(|w| + eps) * g||_2
    Uses a memory-lean two-pass computation with optional CPU backup so high-capacity models
    (~98M params) incur near-zero extra GPU VRAM overhead, then restores exact original weights.
    """

    def __init__(self, model: nn.Module, rho: float = 0.02, eps: float = 1e-6, backup_on_cpu: bool = True):
        self.model = model
        self.rho = float(max(0.0, rho))
        self.eps = float(eps)
        self.backup_on_cpu = bool(backup_on_cpu)
        self._backup: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _is_eligible(name: str, p: nn.Parameter) -> bool:
        if not p.requires_grad or p.grad is None or not p.is_floating_point() or p.ndim < 2:
            return False
        low = name.lower()
        if any(tok in low for tok in ("norm", "grn", "gamma", "beta", "pos_embed", "photometric_stem")):
            return False
        return True

    @torch.no_grad()
    def can_perturb(self) -> bool:
        """Pure pre-check for DDP-synchronized AWP gating without mutating model weights."""
        if self.rho <= 0.0:
            return False
        norm_sq = 0.0
        has_any = False
        for name, p in self.model.named_parameters():
            if not self._is_eligible(name, p):
                continue
            g = p.grad.detach().float()
            if not torch.all(torch.isfinite(g)):
                return False
            sc = torch.abs(p.detach().float()) + self.eps
            sg = sc * g
            norm_sq += float(torch.sum(sg * sg).item())
            has_any = True
        gn = math.sqrt(norm_sq)
        return has_any and gn > 1e-12 and math.isfinite(gn)

    @torch.no_grad()
    def perturb(self) -> bool:
        """Applies two-pass scale-invariant ascent perturbation and backs up exact original weights."""
        if self.rho <= 0.0:
            return False
        self._backup.clear()
        norm_sq = 0.0
        eligible: List[Tuple[str, nn.Parameter]] = []

        # Pass 1: accumulate global scale-invariant gradient norm without storing weight-sized ascent tensors
        for name, p in self.model.named_parameters():
            if not self._is_eligible(name, p):
                continue
            g = p.grad.detach().float()
            if not torch.all(torch.isfinite(g)):
                return False
            scale = torch.abs(p.detach().float()) + self.eps
            scaled_g = scale * g
            norm_sq += float(torch.sum(scaled_g * scaled_g).item())
            eligible.append((name, p))

        grad_norm = math.sqrt(norm_sq)
        if not eligible or grad_norm <= 1e-12 or not math.isfinite(grad_norm):
            return False

        # Pass 2: back up exact weights (on CPU when GPU-resident to save ~390 MB VRAM) and perturb in-place
        step_scale = self.rho / grad_norm
        for name, p in eligible:
            if self.backup_on_cpu and p.device.type != "cpu":
                self._backup[name] = p.detach().cpu().clone()
            else:
                self._backup[name] = p.detach().clone()
            pf = p.detach().float()
            scale = torch.abs(pf) + self.eps
            delta = (scale * scale) * (p.grad.detach().float() * step_scale)
            p.add_(delta.to(dtype=p.dtype))
        return True

    @torch.no_grad()
    def restore(self) -> None:
        """Restores exact original parameters before optimizer.step()."""
        if not self._backup:
            return
        for name, p in self.model.named_parameters():
            if name in self._backup:
                p.copy_(self._backup[name].to(device=p.device, dtype=p.dtype, non_blocking=True))
        self._backup.clear()


class AdaptiveOverfittingController:
    """
    Closed-Loop Self-Regulating Anti-Overfitting Controller.

    Monitors epoch-by-epoch (train_loss, val_composite_score, val_age_mae) and autonomously
    adjusts learning rate, weight decay, stochastic depth drop_path rate, Mixup probability,
    Pass-1 -> Pass-2 early transition, and val-spike rollback without manual babysitting.
    """

    def __init__(
        self,
        initial_drop_path: float = 0.30,
        max_drop_path: float = 0.42,
        initial_weight_decay: float = 0.05,
        max_weight_decay: float = 0.12,
        initial_mixup_prob: float = 0.30,
        max_mixup_prob: float = 0.50,
        patience_before_tighten: int = 2,
        patience_before_pass2: int = 5,
        lr_decay_factor: float = 0.72,
        spike_rollback_margin: float = 1.50,
    ):
        self.initial_drop_path = float(max(1e-6, initial_drop_path))
        self.drop_path = float(initial_drop_path)
        self.max_drop_path = float(max_drop_path)
        self.weight_decay = float(initial_weight_decay)
        self.max_weight_decay = float(max_weight_decay)
        self.mixup_prob = float(initial_mixup_prob)
        self.max_mixup_prob = float(max_mixup_prob)
        self.patience_before_tighten = max(1, int(patience_before_tighten))
        self.patience_before_pass2 = max(2, int(patience_before_pass2))
        self.lr_decay_factor = float(lr_decay_factor)
        self.spike_rollback_margin = float(spike_rollback_margin)

        self.best_val_score: float = float("inf")
        self.best_val_mae: float = float("inf")
        self.prev_train_loss: Optional[float] = None
        self.stale_evals: int = 0
        self.overfit_events: int = 0
        self.actions_log: List[Dict[str, Any]] = []

    def step(
        self,
        epoch: int,
        train_loss: float,
        val_score: float,
        val_mae: float,
        optimizer: Optional[torch.optim.Optimizer] = None,
        model: Optional[nn.Module] = None,
        is_pass2: bool = False,
        scheduler: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates generalization health after a validation epoch and applies closed-loop
        regularization updates directly to `optimizer` and `model` when overfitting is detected.
        """
        improved = val_score < (self.best_val_score - 1e-4)
        train_dropping = (self.prev_train_loss is not None) and (train_loss < self.prev_train_loss - 0.02)
        val_spike = (self.best_val_score < float("inf")) and (val_score > self.best_val_score + self.spike_rollback_margin)

        if improved:
            self.best_val_score = float(val_score)
            self.best_val_mae = min(self.best_val_mae, float(val_mae))
            self.stale_evals = 0
        else:
            self.stale_evals += 1

        action: Dict[str, Any] = {
            "epoch": int(epoch),
            "improved": bool(improved),
            "stale_evals": int(self.stale_evals),
            "overfit_detected": False,
            "tightened_regularization": False,
            "request_rollback": False,
            "request_pass2_transition": False,
            "lr_scale_applied": 1.0,
            "weight_decay": round(self.weight_decay, 5),
            "drop_path": round(self.drop_path, 4),
            "mixup_prob": round(self.mixup_prob, 4),
        }

        if val_spike:
            action["request_rollback"] = True
            action["overfit_detected"] = True

        # Overfitting / plateau trigger: train keeps falling while val stalls, OR repeated stale evals
        should_tighten = (not improved) and (
            (self.stale_evals >= self.patience_before_tighten)
            or (train_dropping and self.stale_evals >= 1 and val_mae > self.best_val_mae + 0.12)
        )

        if should_tighten:
            self.overfit_events += 1
            action["overfit_detected"] = True
            action["tightened_regularization"] = True
            action["lr_scale_applied"] = self.lr_decay_factor
            self.weight_decay = min(self.max_weight_decay, self.weight_decay * 1.18)
            self.drop_path = min(self.max_drop_path, self.drop_path + 0.03)
            if not is_pass2:
                self.mixup_prob = min(self.max_mixup_prob, self.mixup_prob + 0.05)

            if optimizer is not None:
                for pg in optimizer.param_groups:
                    pg["lr"] = max(1e-6, float(pg["lr"]) * self.lr_decay_factor)
                    if "base_lr" in pg:
                        pg["base_lr"] = max(1e-6, float(pg["base_lr"]) * self.lr_decay_factor)
                    if float(pg.get("weight_decay", 0.0)) > 0.0:
                        pg["weight_decay"] = self.weight_decay

            if scheduler is not None and hasattr(scheduler, "base_lrs"):
                scheduler.base_lrs = [
                    max(1e-6, float(blr) * self.lr_decay_factor) for blr in scheduler.base_lrs
                ]

            if model is not None:
                self._apply_drop_path_to_model(model, self.drop_path, initial_drop_path=self.initial_drop_path)

            action["weight_decay"] = round(self.weight_decay, 5)
            action["drop_path"] = round(self.drop_path, 4)
            action["mixup_prob"] = round(self.mixup_prob, 4)

        if (not is_pass2) and self.stale_evals >= self.patience_before_pass2:
            action["request_pass2_transition"] = True

        self.prev_train_loss = float(train_loss)
        self.actions_log.append(action)
        return action

    @staticmethod
    def _apply_drop_path_to_model(
        model: nn.Module,
        drop_path_rate: float,
        initial_drop_path: float = 0.30,
    ) -> int:
        """
        Proportionally scales stochastic depth rates across backbone & Cross-Scale Attention modules
        while strictly preserving the linear depth ramp (so early Stage-0 blocks are never slammed
        from ~0.0 up to 0.35+).
        """
        updated = 0
        target_max = float(max(0.0, min(0.75, drop_path_rate)))
        init_ref = float(max(1e-6, initial_drop_path))
        ratio = target_max / init_ref
        for mod in model.modules():
            if hasattr(mod, "drop_prob") and isinstance(getattr(mod, "drop_prob"), float):
                if not hasattr(mod, "_chronos_init_drop_prob"):
                    setattr(mod, "_chronos_init_drop_prob", float(getattr(mod, "drop_prob")))
                init_p = float(getattr(mod, "_chronos_init_drop_prob"))
                new_p = float(min(0.75, max(0.0, init_p * ratio)))
                setattr(mod, "drop_prob", new_p)
                updated += 1
            elif hasattr(mod, "drop_path_prob") and isinstance(getattr(mod, "drop_path_prob"), float):
                if not hasattr(mod, "_chronos_init_drop_path_prob"):
                    setattr(mod, "_chronos_init_drop_path_prob", float(getattr(mod, "drop_path_prob")))
                init_p = float(getattr(mod, "_chronos_init_drop_path_prob"))
                new_p = float(min(0.75, max(0.0, init_p * ratio)))
                setattr(mod, "drop_path_prob", new_p)
                updated += 1
        return updated


def apply_manifold_biometric_mixup(
    images: torch.Tensor,
    targets: Dict[str, torch.Tensor],
    teacher_batch: Optional[Dict[str, torch.Tensor]] = None,
    alpha: float = 0.4,
    prob: float = 0.30,
    rng: Optional[np.random.RandomState] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[Dict[str, torch.Tensor]], bool]:
    """
    Applies Continuous Biometric Manifold Mixup across a batch:
    - Convexly mixes images: x_mix = lam * x + (1 - lam) * x[perm]
    - Convexly mixes 101-bin LDL, 23-bracket LDL, continuous age, gender probability,
      and teacher soft probabilities / logits.
    - Cleanly zeros `identity` (`-1`) and `has_progression_pair` (`0`) so Re-ID SupCon
      and monotonic same-subject progression are never corrupted by mixed identities.
    """
    B = int(images.shape[0])
    if B < 2 or prob <= 0.0 or alpha <= 0.0:
        return images, targets, teacher_batch, False
    u = float(rng.rand()) if rng is not None else float(np.random.rand())
    if u >= prob:
        return images, targets, teacher_batch, False

    lam_raw = float(rng.beta(alpha, alpha)) if rng is not None else float(np.random.beta(alpha, alpha))
    lam = max(lam_raw, 1.0 - lam_raw)  # lam in [0.5, 1.0] preserves primary anchor stability
    lam = float(min(0.95, max(0.55, lam)))
    perm = torch.randperm(B, device=images.device)

    mixed_images = lam * images + (1.0 - lam) * images[perm]
    mixed_targets = dict(targets)
    for k in ("ldl_101", "ldl_fine_23", "age_continuous", "age_min", "age_max", "gender", "dimorphism_weight", "alpha_sample_weight", "purified_age_weight", "purified_gender_weight"):
        if k in mixed_targets and torch.is_tensor(mixed_targets[k]) and mixed_targets[k].shape[0] == B:
            v = mixed_targets[k]
            mixed_targets[k] = lam * v + (1.0 - lam) * v[perm]

    # Mask validity intersection so mixed rows never mix invalid/missing labels into valid rows
    for mk in ("has_valid_age", "age_mask", "gender_mask"):
        if mk in mixed_targets and torch.is_tensor(mixed_targets[mk]) and mixed_targets[mk].shape[0] == B:
            v = mixed_targets[mk]
            mixed_targets[mk] = v * v[perm]

    if "identity" in mixed_targets and torch.is_tensor(mixed_targets["identity"]):
        mixed_targets["identity"] = torch.full_like(mixed_targets["identity"], -1)
    if "has_progression_pair" in mixed_targets and torch.is_tensor(mixed_targets["has_progression_pair"]):
        mixed_targets["has_progression_pair"] = torch.zeros_like(mixed_targets["has_progression_pair"])

    mixed_teacher: Optional[Dict[str, torch.Tensor]] = None
    if teacher_batch is not None:
        mixed_teacher = dict(teacher_batch)
        for tk in ("teacher_age_logits", "teacher_age_probs", "teacher_fine_interval_logits", "teacher_gender_logit", "teacher_age_agreement", "teacher_gender_consensus"):
            if tk in mixed_teacher and torch.is_tensor(mixed_teacher[tk]) and mixed_teacher[tk].shape[0] == B:
                tv = mixed_teacher[tk]
                mixed_teacher[tk] = lam * tv + (1.0 - lam) * tv[perm]
        if "teacher_age_probs" in mixed_teacher:
            tp = mixed_teacher["teacher_age_probs"]
            mixed_teacher["teacher_age_probs"] = tp / torch.clamp(tp.sum(dim=-1, keepdim=True), min=1e-12)

    return mixed_images, mixed_targets, mixed_teacher, True


def compute_dynamic_ema_decay(
    step: int,
    total_steps: int,
    min_decay: float = 0.990,
    max_decay: float = 0.9985,
) -> float:
    """
    Computes smooth cosine-ramped EMA decay: fast tracking early (0.990), deep flat-basin
    averaging in late Pass 1 & Pass 2 (0.9985), with scale-invariant exponential warmup
    `1 - exp(-(s+1)/tau)` (tau = 8% of total_steps) so decay actually reaches `max_decay`.
    """
    s = max(0, int(step))
    tot = max(1, int(total_steps))
    prog = min(1.0, float(s) / float(tot))
    cosine_target = min_decay + 0.5 * (max_decay - min_decay) * (1.0 - math.cos(math.pi * prog))
    tau = max(10.0, 0.08 * float(tot))
    warmup_scale = 1.0 - math.exp(-float(s + 1) / tau)
    return float(cosine_target * warmup_scale)


def compute_balanced_cohort_ita_weights(
    ages: Sequence[float],
    ita_groups: Optional[Sequence[str]] = None,
    min_weight: float = 0.65,
    max_weight: float = 2.20,
    power: float = 0.5,
) -> np.ndarray:
    """
    Computes bounded inverse-power stratification weights across (Age-Decade x ITA Group)
    so infants (<=5), seniors (>=60), and darker skin tones (ITA V/VI) are never drowned
    out by the majority 20-35 light-skin training cluster.
    """
    ages_arr = np.asarray(ages, dtype=np.float64).reshape(-1)
    N = len(ages_arr)
    if N == 0:
        return np.zeros(0, dtype=np.float32)

    def _age_bucket(a: float) -> str:
        if a <= 5.0:
            return "infant"
        if a <= 12.0:
            return "child"
        if a <= 19.0:
            return "teen"
        if a <= 35.0:
            return "young_adult"
        if a <= 55.0:
            return "mid_adult"
        if a <= 70.0:
            return "senior"
        return "elderly"

    strata: List[str] = []
    has_ita = ita_groups is not None and len(ita_groups) == N
    for i in range(N):
        ab = _age_bucket(float(ages_arr[i]))
        ig = str(ita_groups[i]).strip().lower() if has_ita else "all"
        if ig in ("", "none", "nan", "unknown"):
            ig = "all"
        strata.append(f"{ab}|{ig}")

    counts: Dict[str, int] = {}
    for s in strata:
        counts[s] = counts.get(s, 0) + 1

    raw = np.array([1.0 / (float(counts[s]) ** float(power)) for s in strata], dtype=np.float64)
    raw /= max(float(np.mean(raw)), 1e-12)
    clipped = np.clip(raw, float(min_weight), float(max_weight))
    clipped /= max(float(np.mean(clipped)), 1e-12)
    return clipped.astype(np.float32)
