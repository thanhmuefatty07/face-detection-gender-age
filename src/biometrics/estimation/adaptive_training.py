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
    Smoothly Bounded Kendall-Gal Homoscedastic Task Uncertainty Balancer (legacy compatibility).
    Uses mathematically consistent 0.5 * exp(-s_t) * L_t + 0.5 * (s_t - min_log_var) with
    smooth tanh bounds. For CHRONOS V2 multi-task training, prefer `CAGradMultiTaskProjector`.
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
        mid = 0.5 * (self.max_log_var + self.min_log_var)
        rad = max(0.5 * (self.max_log_var - self.min_log_var), 1e-4)
        for name, loss_val in task_losses.items():
            lv = loss_val.float()
            if name in self.log_vars:
                raw_s = self.log_vars[name].float().squeeze(0)
                s = mid + rad * torch.tanh((raw_s - mid) / rad)
                precision = torch.exp(-s)
                term = 0.5 * precision * lv + 0.5 * (s - self.min_log_var)
                weights_log[f"task_prec_{name}"] = round(float(precision.detach().item()), 4)
            else:
                term = lv
            total = term if total is None else (total + term)

        if total is None:
            zero = torch.tensor(0.0, dtype=torch.float32)
            return zero, weights_log
        return total, weights_log


def _project_onto_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of vector `v` onto the probability simplex {w >= 0, sum(w) = 1}."""
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return arr
    if n == 1:
        return np.ones(1, dtype=np.float64)
    u = np.sort(arr)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, n + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1]) if np.any(cond) else 0
    theta = cssv[rho] / float(rho + 1)
    w = np.maximum(arr - theta, 0.0)
    s = float(np.sum(w))
    return (w / s) if s > 1e-12 else np.full(n, 1.0 / float(n), dtype=np.float64)


class CAGradMultiTaskProjector:
    """
    Conflict-Averse Gradient Descent (CAGrad, Liu et al., NeurIPS 2021) & PCGrad Multi-Task
    Gradient Conflict Resolver with live `cos(g_age, g_gender)` and `cos(g_age, g_reid)` telemetry.

    Replaces the algebraically broken task-uncertainty balancer (P0-5): computes exact pairwise
    task gradient cosines on shared representations and resolves negative-cosine gradient conflicts
    so Age, Distillation, Gender, and Re-ID/Consistency never fight each other on shared layers.
    """

    def __init__(
        self,
        mode: str = "cagrad",
        cagrad_c: float = 0.5,
        rescale: int = 1,
        eps: float = 1e-8,
    ):
        m = str(mode).strip().lower()
        if m not in ("cagrad", "pcgrad"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'cagrad' or 'pcgrad'")
        self.mode = m
        self.cagrad_c = float(max(0.0, min(2.0, cagrad_c)))
        self.rescale = int(rescale)
        self.eps = float(eps)
        self.last_telemetry: Dict[str, Any] = {}
        self.telemetry_history: List[Dict[str, Any]] = []

    def _solve_cagrad_dual(self, gram: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Solves min_{w in Delta^{K-1}} g_w^T g_0 + phi * ||g_w||_2 where g_0 = mean(g_i),
        g_w = sum_i w_i g_i, phi = c * ||g_0||_2, via projected gradient descent on the tiny K-simplex.
        Returns `(simplex_weights w, g_w_norm)`.
        """
        k = int(gram.shape[0])
        if k == 1:
            return np.ones(1, dtype=np.float64), math.sqrt(max(float(gram[0, 0]), 0.0))
        g0_dot = gram.mean(axis=1)  # (K,) -> g_i^T g_0
        g0_norm2 = max(float(gram.mean()), 0.0)
        g0_norm = math.sqrt(g0_norm2)
        phi = self.cagrad_c * g0_norm
        if g0_norm <= self.eps:
            return np.full(k, 1.0 / float(k), dtype=np.float64), 0.0

        w = np.full(k, 1.0 / float(k), dtype=np.float64)
        # Scale step size inversely with Gram spectral norm for deterministic convergence
        lip = max(float(np.linalg.norm(gram, ord=2)), 1e-6)
        lr = 0.5 / lip
        best_w = w.copy()
        best_val = float("inf")
        for _ in range(40):
            gw_gram = gram @ w
            gw_norm2 = max(float(w @ gw_gram), self.eps * self.eps)
            gw_norm = math.sqrt(gw_norm2)
            obj = float(w @ g0_dot) + phi * gw_norm
            if obj < best_val:
                best_val = obj
                best_w = w.copy()
            grad_w = g0_dot + (phi / gw_norm) * gw_gram
            w = _project_onto_simplex(w - lr * grad_w)
        gw_norm_fin = math.sqrt(max(float(best_w @ (gram @ best_w)), 0.0))
        return best_w, gw_norm_fin

    def resolve_flat_gradients(
        self,
        task_grads: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Resolves conflicts across a dict of `{task_name: flat_1d_grad_tensor}` in FP32 and
        returns `(merged_grad_tensor, telemetry_dict)`.
        """
        active_items = [
            (str(name), g.detach().float().reshape(-1))
            for name, g in task_grads.items()
            if g is not None and g.numel() > 0 and bool(torch.isfinite(g).all().item())
        ]
        if not active_items:
            raise ValueError("task_grads must contain at least one finite non-empty gradient tensor")

        names = [it[0] for it in active_items]
        vecs = torch.stack([it[1] for it in active_items], dim=0)  # (K, P)
        k = int(vecs.shape[0])
        gram_t = torch.matmul(vecs, vecs.t())  # (K, K)
        norms = torch.sqrt(torch.clamp(torch.diag(gram_t), min=self.eps * self.eps))

        pairwise_cos: Dict[str, float] = {}
        num_conflicts = 0
        for i in range(k):
            for j in range(i + 1, k):
                c_ij = float(torch.clamp(gram_t[i, j] / (norms[i] * norms[j] + self.eps), -1.0, 1.0).item())
                pairwise_cos[f"cos_{names[i]}_{names[j]}"] = round(c_ij, 5)
                if c_ij < 0.0:
                    num_conflicts += 1

        def _find_pair_cos(tok_a: Tuple[str, ...], tok_b: Tuple[str, ...]) -> Optional[float]:
            idx_a = next((idx for idx, nm in enumerate(names) if any(t in nm.lower() for t in tok_a)), None)
            idx_b = next((idx for idx, nm in enumerate(names) if any(t in nm.lower() for t in tok_b)), None)
            if idx_a is None or idx_b is None or idx_a == idx_b:
                return None
            return round(
                float(torch.clamp(gram_t[idx_a, idx_b] / (norms[idx_a] * norms[idx_b] + self.eps), -1.0, 1.0).item()),
                5,
            )

        cos_age_gender = _find_pair_cos(("age", "sup"), ("gender",))
        cos_age_reid = _find_pair_cos(("age", "sup"), ("reid", "cons"))
        cos_age_distill = _find_pair_cos(("age", "sup"), ("distill", "kd"))

        if k == 1:
            merged = vecs[0]
            weights_map = {names[0]: 1.0}
        elif self.mode == "pcgrad":
            proj_vecs = vecs.clone()
            for i in range(k):
                for j in range(k):
                    if i == j:
                        continue
                    dot_ij = torch.dot(proj_vecs[i], vecs[j])
                    if float(dot_ij.item()) < 0.0:
                        denom_j = torch.dot(vecs[j], vecs[j]) + self.eps
                        proj_vecs[i] = proj_vecs[i] - (dot_ij / denom_j) * vecs[j]
            merged = proj_vecs.sum(dim=0)
            weights_map = {nm: round(1.0 / float(k), 4) for nm in names}
        else:
            # CAGrad (Liu et al., NeurIPS 2021)
            gram_np = gram_t.cpu().numpy().astype(np.float64)
            w_np, gw_norm = self._solve_cagrad_dual(gram_np)
            g0 = vecs.mean(dim=0)
            g0_norm = float(torch.norm(g0).item())
            w_t = torch.from_numpy(w_np.astype(np.float32)).to(device=vecs.device)
            gw = torch.matmul(w_t.unsqueeze(0), vecs).squeeze(0)
            phi = self.cagrad_c * g0_norm
            if gw_norm > self.eps:
                d_vec = g0 + (phi / (gw_norm + self.eps)) * gw
            else:
                d_vec = g0
            # Rescale to preserve sum-of-tasks gradient magnitude cleanly (matches standard multi-task step size)
            if self.rescale == 1:
                merged = d_vec * (float(k) / (1.0 + self.cagrad_c ** 2))
            else:
                merged = d_vec * float(k)
            weights_map = {names[i]: round(float(w_np[i]), 4) for i in range(k)}

        telemetry: Dict[str, Any] = {
            "mode": self.mode,
            "num_tasks": k,
            "num_conflicts": num_conflicts,
            "cos_age_gender": cos_age_gender,
            "cos_age_reid": cos_age_reid,
            "cos_age_distill": cos_age_distill,
            "pairwise_cos": pairwise_cos,
            "task_weights": weights_map,
        }
        self.last_telemetry = telemetry
        return merged, telemetry

    def resolve_and_accumulate_on_shared(
        self,
        task_losses: Dict[str, torch.Tensor],
        shared_params: Sequence[nn.Parameter],
        scale: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Computes per-task gradients wrt `shared_params` via `torch.autograd.grad`, projects
        conflicts via CAGrad/PCGrad, and writes the conflict-free combined gradient into
        `p.grad` (additive if `p.grad` already exists from gradient accumulation).
        Returns live gradient-cosine telemetry dictionary.
        """
        params = [p for p in shared_params if p.requires_grad]
        if not params or not task_losses:
            return {"mode": self.mode, "num_tasks": 0, "num_conflicts": 0}

        items = [(str(k), v) for k, v in task_losses.items() if torch.is_tensor(v) and v.requires_grad]
        if not items:
            return {"mode": self.mode, "num_tasks": 0, "num_conflicts": 0}

        flat_grads: Dict[str, torch.Tensor] = {}
        shapes = [p.shape for p in params]
        numels = [p.numel() for p in params]
        for idx, (t_name, t_loss) in enumerate(items):
            grads = torch.autograd.grad(
                t_loss,
                params,
                retain_graph=True,
                allow_unused=True,
            )
            chunks = [
                (g.detach().float().reshape(-1) if g is not None else torch.zeros(n, device=p.device, dtype=torch.float32))
                for g, n, p in zip(grads, numels, params)
            ]
            flat_vec = torch.cat(chunks, dim=0)
            if float(torch.norm(flat_vec).item()) > self.eps and bool(torch.isfinite(flat_vec).all().item()):
                flat_grads[t_name] = flat_vec

        if not flat_grads:
            return {"mode": self.mode, "num_tasks": 0, "num_conflicts": 0}

        merged, telemetry = self.resolve_flat_gradients(flat_grads)
        offset = 0
        sc = float(scale)
        for p, sh, n in zip(params, shapes, numels):
            g_slice = (merged[offset : offset + n].view(sh) * sc).to(dtype=p.dtype)
            offset += n
            if p.grad is None:
                p.grad = g_slice.clone()
            else:
                p.grad.add_(g_slice)
        self.telemetry_history.append(telemetry)
        if len(self.telemetry_history) > 256:
            self.telemetry_history = self.telemetry_history[-256:]
        return telemetry

    def resolve_task_weights(
        self,
        task_losses: Dict[str, torch.Tensor],
        shared_tensors: Sequence[torch.Tensor],
    ) -> Tuple[Dict[str, float], Dict[str, Any]]:
        """
        DDP-safe & AMP-GradScaler-safe CAGrad bottleneck solver: computes per-task gradients
        with respect to shared activation bottleneck tensor(s) (e.g. backbone Stage-4 feature map
        `s4` or `(z_fused, z4)`), solves the exact CAGrad dual simplex for conflict-averse scalar
        task weights `alpha_k >= 0`, and records live `cos_age_gender`, `cos_age_reid`,
        `cos_age_distill`, and `num_conflicts` telemetry without triggering DDP reducer hooks.
        """
        tensors = [t for t in shared_tensors if torch.is_tensor(t) and t.requires_grad]
        items = [(str(k), v) for k, v in task_losses.items() if torch.is_tensor(v) and v.requires_grad]
        default_w = {str(k): 1.0 for k in task_losses.keys()}
        if not tensors or len(items) < 2:
            return default_w, {"mode": self.mode, "num_tasks": len(items), "num_conflicts": 0}

        flat_grads: Dict[str, torch.Tensor] = {}
        numels = [t.numel() for t in tensors]
        for t_name, t_loss in items:
            grads = torch.autograd.grad(
                t_loss,
                tensors,
                retain_graph=True,
                allow_unused=True,
            )
            chunks = [
                (g.detach().float().reshape(-1) if g is not None else torch.zeros(n, device=t.device, dtype=torch.float32))
                for g, n, t in zip(grads, numels, tensors)
            ]
            flat_vec = torch.cat(chunks, dim=0)
            if float(torch.norm(flat_vec).item()) > self.eps and bool(torch.isfinite(flat_vec).all().item()):
                flat_grads[t_name] = flat_vec

        if len(flat_grads) < 2:
            return default_w, {"mode": self.mode, "num_tasks": len(flat_grads), "num_conflicts": 0}

        names = list(flat_grads.keys())
        vecs = torch.stack([flat_grads[nm] for nm in names], dim=0)
        k = int(vecs.shape[0])
        gram_t = torch.matmul(vecs, vecs.t())
        norms = torch.sqrt(torch.clamp(torch.diag(gram_t), min=self.eps * self.eps))

        pairwise_cos: Dict[str, float] = {}
        num_conflicts = 0
        for i in range(k):
            for j in range(i + 1, k):
                c_ij = float(torch.clamp(gram_t[i, j] / (norms[i] * norms[j] + self.eps), -1.0, 1.0).item())
                pairwise_cos[f"cos_{names[i]}_{names[j]}"] = round(c_ij, 5)
                if c_ij < 0.0:
                    num_conflicts += 1

        def _find_pair_cos(tok_a: Tuple[str, ...], tok_b: Tuple[str, ...]) -> Optional[float]:
            idx_a = next((idx for idx, nm in enumerate(names) if any(t in nm.lower() for t in tok_a)), None)
            idx_b = next((idx for idx, nm in enumerate(names) if any(t in nm.lower() for t in tok_b)), None)
            if idx_a is None or idx_b is None or idx_a == idx_b:
                return None
            return round(
                float(torch.clamp(gram_t[idx_a, idx_b] / (norms[idx_a] * norms[idx_b] + self.eps), -1.0, 1.0).item()),
                5,
            )

        # Solve CAGrad dual ONCE for exact non-negative scalar task multipliers alpha_i >= 0
        gram_np = gram_t.cpu().numpy().astype(np.float64)
        w_np, gw_norm = self._solve_cagrad_dual(gram_np)
        g0_norm = float(torch.norm(vecs.mean(dim=0)).item())
        scale_div = (1.0 + self.cagrad_c ** 2) if self.rescale == 1 else 1.0
        alpha_map = dict(default_w)
        for idx, nm in enumerate(names):
            if gw_norm > self.eps:
                a_i = (1.0 + (self.cagrad_c * g0_norm / (gw_norm + self.eps)) * float(k) * float(w_np[idx])) / scale_div
            else:
                a_i = 1.0
            alpha_map[nm] = float(np.clip(a_i, 0.15, 3.0))

        telemetry: Dict[str, Any] = {
            "mode": self.mode,
            "num_tasks": k,
            "num_conflicts": num_conflicts,
            "cos_age_gender": _find_pair_cos(("age", "sup"), ("gender",)),
            "cos_age_reid": _find_pair_cos(("age", "sup"), ("reid", "cons")),
            "cos_age_distill": _find_pair_cos(("age", "sup"), ("distill", "kd")),
            "pairwise_cos": pairwise_cos,
            "task_weights": {names[i]: round(float(w_np[i]), 4) for i in range(k)},
            "effective_loss_multipliers": {nm: round(alpha_map[nm], 4) for nm in names},
        }
        self.last_telemetry = telemetry
        self.telemetry_history.append(telemetry)
        if len(self.telemetry_history) > 256:
            self.telemetry_history = self.telemetry_history[-256:]
        return alpha_map, telemetry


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
    for k in (
        "ldl_101",
        "ldl_fine_23",
        "age_continuous",
        "age_min",
        "age_max",
        "gender",
        "dimorphism_weight",
        "alpha_sample_weight",
        "effective_age_weight",
        "purified_age_weight",
        "purified_gender_weight",
    ):
        if k in mixed_targets and torch.is_tensor(mixed_targets[k]) and mixed_targets[k].shape[0] == B:
            v = mixed_targets[k]
            mixed_targets[k] = lam * v + (1.0 - lam) * v[perm]

    # P0-3: Mask validity intersection (including point_age_mask!) + logical OR on is_interval_age
    for mk in ("has_valid_age", "age_mask", "point_age_mask", "gender_mask"):
        if mk in mixed_targets and torch.is_tensor(mixed_targets[mk]) and mixed_targets[mk].shape[0] == B:
            v = mixed_targets[mk]
            mixed_targets[mk] = v * v[perm]
    if "is_interval_age" in mixed_targets and torch.is_tensor(mixed_targets["is_interval_age"]) and mixed_targets["is_interval_age"].shape[0] == B:
        v_iv = mixed_targets["is_interval_age"]
        mixed_targets["is_interval_age"] = torch.maximum(v_iv, v_iv[perm])
    if "provenance_id" in mixed_targets and torch.is_tensor(mixed_targets["provenance_id"]) and mixed_targets["provenance_id"].shape[0] == B:
        pv = mixed_targets["provenance_id"]
        mixed_targets["provenance_id"] = torch.where(pv == pv[perm], pv, torch.full_like(pv, 2))

    # P0-3: Strictly zero Re-ID identity supervision & Re-ID distillation on mixed samples!
    if "identity" in mixed_targets and torch.is_tensor(mixed_targets["identity"]):
        mixed_targets["identity"] = torch.full_like(mixed_targets["identity"], -1)
    if "has_progression_pair" in mixed_targets and torch.is_tensor(mixed_targets["has_progression_pair"]):
        mixed_targets["has_progression_pair"] = torch.zeros_like(mixed_targets["has_progression_pair"])
    mixed_targets["reid_mask"] = torch.zeros(B, device=images.device, dtype=torch.float32)

    mixed_teacher: Optional[Dict[str, torch.Tensor]] = None
    if teacher_batch is not None:
        mixed_teacher = dict(teacher_batch)
        for tk in ("teacher_age_probs", "teacher_age_agreement", "teacher_acmd_weight", "teacher_gender_consensus"):
            if tk in mixed_teacher and torch.is_tensor(mixed_teacher[tk]) and mixed_teacher[tk].shape[0] == B:
                tv = mixed_teacher[tk]
                mixed_teacher[tk] = lam * tv + (1.0 - lam) * tv[perm]
        if "teacher_age_probs" in mixed_teacher:
            tp = mixed_teacher["teacher_age_probs"].float()
            tp = tp / torch.clamp(tp.sum(dim=-1, keepdim=True), min=1e-6)
            mixed_teacher["teacher_age_probs"] = tp
            mixed_teacher["teacher_age_logits"] = torch.log(torch.clamp(tp, min=1e-6))
        elif "teacher_age_logits" in mixed_teacher and torch.is_tensor(mixed_teacher["teacher_age_logits"]) and mixed_teacher["teacher_age_logits"].shape[0] == B:
            tp = torch.softmax(mixed_teacher["teacher_age_logits"].float(), dim=-1)
            tp = lam * tp + (1.0 - lam) * tp[perm]
            tp = tp / torch.clamp(tp.sum(dim=-1, keepdim=True), min=1e-6)
            mixed_teacher["teacher_age_probs"] = tp
            mixed_teacher["teacher_age_logits"] = torch.log(torch.clamp(tp, min=1e-6))
        # Blend 23-bracket interval & gender teacher logits in probability space (never extreme-logit skew!)
        if "teacher_fine_interval_logits" in mixed_teacher and torch.is_tensor(mixed_teacher["teacher_fine_interval_logits"]) and mixed_teacher["teacher_fine_interval_logits"].shape[0] == B:
            iv_p = torch.softmax(mixed_teacher["teacher_fine_interval_logits"].float(), dim=-1)
            iv_m = lam * iv_p + (1.0 - lam) * iv_p[perm]
            iv_m = iv_m / torch.clamp(iv_m.sum(dim=-1, keepdim=True), min=1e-6)
            mixed_teacher["teacher_fine_interval_logits"] = torch.log(torch.clamp(iv_m, min=1e-6))
        if "teacher_gender_logit" in mixed_teacher and torch.is_tensor(mixed_teacher["teacher_gender_logit"]) and mixed_teacher["teacher_gender_logit"].shape[0] == B:
            gp = torch.sigmoid(mixed_teacher["teacher_gender_logit"].float())
            gp_m = torch.clamp(lam * gp + (1.0 - lam) * gp[perm], min=1e-4, max=1.0 - 1e-4)
            mixed_teacher["teacher_gender_logit"] = torch.log(gp_m / (1.0 - gp_m))
        mixed_teacher["teacher_reid_mask"] = torch.zeros(B, device=images.device, dtype=torch.float32)
        for z_k in ("teacher_has_reid_512", "teacher_has_rel_features", "teacher_has_rel_feat_512", "teacher_has_farl_512"):
            if z_k in mixed_teacher and torch.is_tensor(mixed_teacher[z_k]):
                mixed_teacher[z_k] = torch.zeros_like(mixed_teacher[z_k])
        for rf_k in ("teacher_rel_features", "rel_features", "teacher_feat", "teacher_farl_512"):
            if rf_k in mixed_teacher and torch.is_tensor(mixed_teacher[rf_k]) and mixed_teacher[rf_k].shape[0] == B:
                rv = mixed_teacher[rf_k].float()
                mixed_teacher[rf_k] = torch.nn.functional.normalize(lam * rv + (1.0 - lam) * rv[perm], p=2, dim=-1, eps=1e-6)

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
