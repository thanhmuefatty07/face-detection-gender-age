"""
Biometric Multi-Task Deep Neural Architectures (CHRONOS-HybridNet V1-Base & ConvNeXt-V2)
======================================================================================
Provides a mathematically, biologically, and photometrically grounded multi-task biometric
architecture engineered for 23-bracket (3-5 year) age intervals, continuous 101-bin Label
Distribution Learning (LDL), craniofacial dimorphic gender, heteroscedastic aleatoric
uncertainty, and orthogonal unit-hypersphere Re-ID:

1. PhotometricRetinexStem (Lambertian-Specular Dichromatic Decomposition, FP32-guarded):
   - Multi-scale homomorphic log-reflectance extraction (Weber-Fechner / Retinex)
     canceling directional raking illumination gradients and cast shadows.
   - Differentiable luminance reliability envelope w(Y) = 4*Y*(1-Y) suppressing
     specular highlight bloom and low-light read-noise floors.
   - ConvNeXt-V2 Global Response Normalization (GRN) residual gating.
2. CHRONOS-HybridNet V1-Base (~98.5M params) & Multi-Scale Biometric Fusion:
   - Backbone: convnextv2_base.fcmae_ft_in22k_in1k channels [128, 256, 512, 1024]
     (or any timm multi-scale backbone / legacy v0 convnextv2_tiny for strict backward compatibility).
   - Stage 2 & Stage 3: GroupNorm CoordinateAttention + Cauchy-Lorentzian Bilateral Symmetry
     + Shift-Equivariant BlurPool2d anti-aliasing.
   - 3-Layer Cross-Scale Global Self-Attention Transformer on bilinear-aligned 7x7 (=49) tokens
     (explicit matmul/softmax -> 100% ONNX opset 14/17, TorchScript, OpenVINO, Metal MPS & CoreML safe).
   - Stage 4 Isolated Macro Global-Local Branch (z4): strict zero-gradient isolation from Stage 2/3
     for craniofacial gender & identity invariance.
3. Hierarchical Coarse-to-Fine Head Routing & Orthogonal Disentanglement (z_morph _|_ z_id):
   - Head 1A (23-Bracket Fine Interval Prior): z_fused -> 23 coarse-to-fine biological stage logits.
   - Head 1B (101-Bin Continuous Age LDL): z_fused -> 101 fine logits coupled with 23-bracket prior.
   - Head 2 (Gender): z4 ONLY -> dimorphism logit (macro craniofacial bone invariance).
   - Head 3 (Aleatoric Uncertainty): z_fused -> log-variance log(sigma^2).
   - Head 4 (Re-ID Identity): z4 ONLY -> 128-D (V1-Base) or 64-D (legacy/Tiny) unit-sphere vector,
     explicitly decorrelated from z_morph via morph_orth_proj.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:
    timm = None

from .intervals import FINE_AGE_INTERVALS, NUM_FINE_AGE_INTERVALS
from .checkpoint import (
    DEFAULT_MAX_SHARD_BYTES,
    build_model_from_checkpoint,
    load_sharded_checkpoint,
    save_sharded_checkpoint,
)

MODEL_ARCHITECTURE_NAME: str = "CHRONOS-HybridNet-V2-Base"

PROVENANCE_CHRONOLOGICAL_ID: int = 0
PROVENANCE_APPARENT_ID: int = 1
PROVENANCE_AGNOSTIC_ID: int = 2
PROVENANCE_UNKNOWN_ID: int = PROVENANCE_AGNOSTIC_ID
NUM_PROVENANCE_MODES: int = 3


def soft_bound_log_variance(
    raw_log_var: torch.Tensor,
    min_log_var: float = -6.0,
    max_log_var: float = 5.0,
) -> torch.Tensor:
    """
    Smooth tanh-bounded log-variance s = s_mid + s_rad * tanh((raw - s_mid) / s_rad).
    Guarantees strictly positive derivative sech^2(...) everywhere (zero gradient death on
    early high-MAE batches unlike hard torch.clamp) while keeping s inside (min_log_var, max_log_var).
    """
    work_dtype = torch.float32 if raw_log_var.dtype in (torch.float16, torch.bfloat16) else raw_log_var.dtype
    x = raw_log_var.to(dtype=work_dtype)
    mid = 0.5 * (float(max_log_var) + float(min_log_var))
    rad = max(0.5 * (float(max_log_var) - float(min_log_var)), 1e-4)
    return mid + rad * torch.tanh((x - mid) / rad)


def map_provenance_label_to_id(label: Any) -> int:
    """Maps raw age_label_provenance / mode strings to {0: chronological, 1: apparent, 2: agnostic}."""
    if label is None:
        return PROVENANCE_AGNOSTIC_ID
    if isinstance(label, (int, float)) and not isinstance(label, bool):
        ival = int(label)
        if ival in (PROVENANCE_CHRONOLOGICAL_ID, PROVENANCE_APPARENT_ID, PROVENANCE_AGNOSTIC_ID):
            return ival
        return PROVENANCE_AGNOSTIC_ID
    s = str(label).strip().lower()
    if not s or s in ("auto", "agnostic", "unknown", "none", "nan", "null", "mixed", "interval"):
        return PROVENANCE_AGNOSTIC_ID
    if "interval" in s:
        return PROVENANCE_AGNOSTIC_ID
    if "chron" in s or "dob" in s or "birth" in s or "passport" in s or "verified" in s:
        return PROVENANCE_CHRONOLOGICAL_ID
    if "appar" in s or "perceiv" in s or "crowd" in s or "estim" in s:
        return PROVENANCE_APPARENT_ID
    return PROVENANCE_AGNOSTIC_ID


def _build_fine_interval_partition_matrix(num_age_bins: int = 101) -> torch.Tensor:
    """
    Constructs the exact binary partition matrix M in {0, 1}^{K x 23}
    mapping K integer age bins [0..K-1] to the 23 fine 3-5 year age intervals.
    """
    mat = torch.zeros((num_age_bins, NUM_FINE_AGE_INTERVALS), dtype=torch.float32)
    for iv_idx, (_, low, high) in enumerate(FINE_AGE_INTERVALS):
        if int(low) < num_age_bins:
            l_clamped = max(0, int(low))
            h_clamped = min(num_age_bins - 1, int(high))
            if h_clamped >= l_clamped:
                mat[l_clamped : h_clamped + 1, iv_idx] = 1.0
    return mat


class GlobalResponseNorm2d(nn.Module):
    """
    ConvNeXt-V2 Global Response Normalization for 2D feature maps (Woo et al., CVPR 2023).
    Computes spatial L2 norm in float32 to prevent FP16 overflow on high-resolution maps.
    """

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        gx = torch.sqrt(torch.mean(x_f * x_f, dim=(2, 3), keepdim=True) + self.eps)
        nx = gx / (gx.mean(dim=1, keepdim=True) + self.eps)
        out = x_f + self.gamma.float() * (x_f * nx) + self.beta.float()
        return out.to(dtype=orig_dtype)


class GlobalResponseNorm1d(nn.Module):
    """
    ConvNeXt-V2 Global Response Normalization for 1D feature embeddings (B, D).
    Promotes neuron diversity across multi-scale fused biometric representations.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.gamma = nn.Parameter(torch.zeros(1, dim))
        self.beta = nn.Parameter(torch.zeros(1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        gx = torch.abs(x_f)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        out = x_f + self.gamma.float() * (x_f * nx) + self.beta.float()
        return out.to(dtype=orig_dtype)


class PhotometricRetinexStem(nn.Module):
    """
    Physical Dichromatic & Multi-Scale Retinex (MSR) Illumination-Invariant Stem Adapter.
    Executes strictly in float32 when outer CUDA/MPS FP16 autocast is active to prevent
    logarithmic underflow and numerical drift.
    """

    def __init__(
        self,
        channels: int = 3,
        hidden_channels: int = 24,
        hidden_dim: Optional[int] = None,
        eps: float = 1e-4,
        align_imagenet_norm: bool = False,
    ):
        super().__init__()
        if hidden_dim is not None:
            hidden_channels = int(hidden_dim)
        self.channels = int(channels)
        self.eps = float(eps)
        self.align_imagenet_norm = bool(align_imagenet_norm)
        self.register_buffer("kernel_fine", self._build_gaussian_kernel(kernel_size=5, sigma=1.2))
        self.register_buffer("kernel_coarse", self._build_gaussian_kernel(kernel_size=9, sigma=2.5))
        self.register_buffer(
            "luma_weights",
            torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
        )
        if self.align_imagenet_norm:
            self.register_buffer(
                "imagenet_mean",
                torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            )
            self.register_buffer(
                "imagenet_std",
                torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            )
        self.dw_conv = nn.Conv2d(10, 10, kernel_size=5, padding=2, groups=10, bias=False)
        self.norm = nn.GroupNorm(num_groups=2, num_channels=10)
        self.pw_expand = nn.Conv2d(10, hidden_channels, kernel_size=1)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm2d(hidden_channels)
        self.pw_proj = nn.Conv2d(hidden_channels, 3, kernel_size=1)
        self.residual_gate = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))

    @staticmethod
    def _build_gaussian_kernel(kernel_size: int, sigma: float) -> torch.Tensor:
        coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
        g1d = torch.exp(-(coords ** 2) / (2.0 * (sigma ** 2)))
        g2d = torch.outer(g1d, g1d)
        g2d = g2d / torch.sum(g2d)
        return g2d.view(1, 1, kernel_size, kernel_size).repeat(3, 1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing() and (x.ndim != 4 or x.shape[1] != 3):
            return x
        orig_dtype = x.dtype
        if not torch.jit.is_tracing() and x.device.type in ("cuda", "mps"):
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                return self._forward_fp32(x, orig_dtype)
        return self._forward_fp32(x, orig_dtype)

    def _forward_fp32(self, x: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
        x_f = x.float()
        img_01 = torch.clamp((x_f + 1.0) * 0.5, min=self.eps, max=1.0)
        log_i = torch.log(img_01 + self.eps)
        pad_f = self.kernel_fine.shape[-1] // 2
        pad_c = self.kernel_coarse.shape[-1] // 2
        if torch.jit.is_tracing():
            mode_f = "reflect"
            mode_c = "reflect"
        else:
            h_in, w_in = img_01.shape[2], img_01.shape[3]
            mode_f = "reflect" if (h_in > pad_f and w_in > pad_f) else "replicate"
            mode_c = "reflect" if (h_in > pad_c and w_in > pad_c) else "replicate"
        illum_fine = F.conv2d(
            F.pad(img_01, (pad_f, pad_f, pad_f, pad_f), mode=mode_f),
            self.kernel_fine.float(),
            groups=3,
        )
        r_fine = log_i - torch.log(torch.clamp(illum_fine, min=self.eps))
        illum_coarse = F.conv2d(
            F.pad(img_01, (pad_c, pad_c, pad_c, pad_c), mode=mode_c),
            self.kernel_coarse.float(),
            groups=3,
        )
        r_coarse = log_i - torch.log(torch.clamp(illum_coarse, min=self.eps))
        luma = torch.sum(img_01 * self.luma_weights.float(), dim=1, keepdim=True)
        exposure_weight = 4.0 * luma * (1.0 - luma)
        feat_in = torch.cat([x_f, r_fine, r_coarse, exposure_weight], dim=1)

        dw_out = F.conv2d(feat_in, self.dw_conv.weight.float(), bias=None, stride=1, padding=2, groups=10)
        norm_out = F.group_norm(
            dw_out,
            self.norm.num_groups,
            self.norm.weight.float() if self.norm.weight is not None else None,
            self.norm.bias.float() if self.norm.bias is not None else None,
            self.norm.eps,
        )
        pw1_out = F.conv2d(
            norm_out,
            self.pw_expand.weight.float(),
            self.pw_expand.bias.float() if self.pw_expand.bias is not None else None,
        )
        grn_out = self.grn(self.act(pw1_out))
        delta = F.conv2d(
            grn_out,
            self.pw_proj.weight.float(),
            self.pw_proj.bias.float() if self.pw_proj.bias is not None else None,
        )
        if self.align_imagenet_norm:
            # Align Retinex-corrected [-1, 1] representation to exact ImageNet mean/std expected by
            # pretrained ConvNeXt-V2 / RepViT weights (fixing the 2x input-scale mismatch).
            retinex_m11 = torch.clamp(x_f + torch.tanh(self.residual_gate.float()) * delta, min=-1.5, max=1.5)
            retinex_01 = (retinex_m11 + 1.0) * 0.5
            out = torch.clamp(
                (retinex_01 - self.imagenet_mean.float()) / self.imagenet_std.float(),
                min=-3.5,
                max=3.5,
            )
            return out.to(dtype=orig_dtype)
        out = torch.clamp(x_f + torch.tanh(self.residual_gate.float()) * delta, min=-2.5, max=2.5)
        return out.to(dtype=orig_dtype)


class ImageNetAffineNorm(nn.Module):
    """
    Zero-parameter fixed `[-1, 1] -> ImageNet` affine normalizer for `--edge-stem light`
    models (`use_photometric_stem=False, align_imagenet_norm=True`), preventing the ~2.2x
    input-scale handicap on pretrained ConvNeXt-V2 / RepViT backbones while fusing to
    zero runtime overhead in ONNX/OpenVINO/CoreML/MPS.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_01 = (x.float() + 1.0) * 0.5
        out = torch.clamp(
            (x_01 - self.imagenet_mean.float()) / self.imagenet_std.float(),
            min=-3.5,
            max=3.5,
        )
        return out.to(dtype=orig_dtype)


class EpidermalHighFreqBranch(nn.Module):
    """
    Lightweight Pure-CNN High-Frequency Epidermal Wrinkle Branch (CHRONOS V2):
    Remedies ConvNeXt's 7x7 DWConv texture smoothing by tapping Sobel-X/Y + 3x3 Laplacian
    micro-wrinkle energy directly from input resolution alongside a 3x3 residual stack.
    100% Pure CNN (zero Transformer / col2im ops -> ONNX, OpenVINO, MPS, CoreML safe).
    """

    def __init__(self, out_dim: int = 128, base_channels: int = 32):
        super().__init__()
        self.out_dim = int(out_dim)
        c1 = int(base_channels)
        c2 = int(base_channels * 2)
        self.register_buffer(
            "luma_weights",
            torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
        )
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 4.0
        sobel_y = sobel_x.t().contiguous()
        laplacian = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]], dtype=torch.float32) / 4.0
        hf_kernels = torch.stack([sobel_x, sobel_y, laplacian], dim=0).unsqueeze(1)  # (3, 1, 3, 3)
        self.register_buffer("hf_kernels", hf_kernels)

        # Input: 4 high-frequency channels [Gx, Gy, Lap, |G|] + 3 RGB residual channels = 7
        self.stage1 = nn.Sequential(
            nn.Conv2d(7, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=_pick_gn_groups(c1, 8), num_channels=c1),
            nn.SiLU(),
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, groups=c1, bias=False),
            nn.Conv2d(c1, c1, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=_pick_gn_groups(c1, 8), num_channels=c1),
            nn.SiLU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=_pick_gn_groups(c2, 8), num_channels=c2),
            nn.SiLU(),
            nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1, groups=c2, bias=False),
            nn.Conv2d(c2, c2, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=_pick_gn_groups(c2, 8), num_channels=c2),
            nn.SiLU(),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(c2, self.out_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=_pick_gn_groups(self.out_dim, 8), num_channels=self.out_dim),
            nn.SiLU(),
            GlobalResponseNorm2d(self.out_dim),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(self.out_dim * 2, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.SiLU(),
        )
        self.hf_gate = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

    def _extract_hf_channels_fp32(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        luma = torch.sum(x_f * self.luma_weights.to(device=x_f.device, dtype=torch.float32), dim=1, keepdim=True)
        pad_mode = "reflect" if (torch.jit.is_tracing() or (x_f.shape[2] > 1 and x_f.shape[3] > 1)) else "replicate"
        luma_pad = F.pad(luma, (1, 1, 1, 1), mode=pad_mode)
        hf3 = F.conv2d(luma_pad, self.hf_kernels.to(device=x_f.device, dtype=torch.float32))
        gx = hf3[:, 0:1]
        gy = hf3[:, 1:2]
        grad_mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        return torch.cat([hf3, grad_mag, x_f], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        if not torch.jit.is_tracing() and x.device.type in ("cuda", "mps"):
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                hf_in = self._extract_hf_channels_fp32(x)
        else:
            hf_in = self._extract_hf_channels_fp32(x)
        h = self.stage3(self.stage2(self.stage1(hf_in.to(dtype=orig_dtype))))
        z_cat = torch.cat([torch.flatten(self.avg_pool(h), 1), torch.flatten(self.max_pool(h), 1)], dim=-1)
        z_hf = self.proj(z_cat)
        gate = torch.tanh(self.hf_gate.to(dtype=z_hf.dtype))
        return z_hf * (0.5 + 0.5 * gate)


class ProvenanceDualModeAdapter(nn.Module):
    """
    Provenance-Conditioned Dual-Mode Age Adapter (Chronological DOB vs Apparent Perceived Age).
    Modulates `z_fused` via lightweight FiLM (gamma, beta) + residual gating strictly before the
    age heads (never touching Gender or Re-ID Stage-4 features). Includes mode dropout during
    training so mode='auto' remains robust while mode='chronological' eliminates apparent-age
    downward drag on 75+ chronological cohorts.
    """

    def __init__(self, fused_dim: int = 768, embed_dim: int = 64, mode_dropout_prob: float = 0.10):
        super().__init__()
        self.fused_dim = int(fused_dim)
        self.embed_dim = int(embed_dim)
        self.mode_dropout_prob = float(max(0.0, min(0.5, mode_dropout_prob)))
        self.prov_embed = nn.Embedding(NUM_PROVENANCE_MODES, self.embed_dim)
        self.film_mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 2),
            nn.SiLU(),
            nn.Linear(self.embed_dim * 2, self.fused_dim * 2),
        )
        # Small non-zero init ensures immediate Step-1 gradients into prov_embed without early shock
        nn.init.normal_(self.film_mlp[2].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.film_mlp[2].bias)
        self.mode_gate = nn.Parameter(torch.tensor(0.20, dtype=torch.float32))
        self.norm = nn.LayerNorm(self.fused_dim)

    def resolve_ids(
        self,
        batch_size: int,
        device: torch.device,
        provenance_id: Optional[torch.Tensor] = None,
        provenance_mode: Optional[str] = None,
    ) -> torch.Tensor:
        if provenance_id is not None:
            ids = provenance_id.to(device=device, dtype=torch.long).reshape(-1)
            if ids.numel() == 1 and batch_size > 1:
                ids = ids.expand(batch_size)
            ids = torch.clamp(ids, min=0, max=NUM_PROVENANCE_MODES - 1)
        else:
            mode_val = (
                map_provenance_label_to_id(provenance_mode)
                if provenance_mode is not None
                else PROVENANCE_CHRONOLOGICAL_ID
            )
            ids = torch.full((batch_size,), mode_val, device=device, dtype=torch.long)

        if self.training and self.mode_dropout_prob > 0.0 and not torch.jit.is_tracing():
            drop_mask = torch.rand(batch_size, device=device) < self.mode_dropout_prob
            ids = torch.where(drop_mask, torch.full_like(ids, PROVENANCE_AGNOSTIC_ID), ids)
        return ids

    def forward(
        self,
        z_fused: torch.Tensor,
        provenance_id: Optional[torch.Tensor] = None,
        provenance_mode: Optional[str] = None,
    ) -> torch.Tensor:
        ids = self.resolve_ids(
            batch_size=z_fused.shape[0],
            device=z_fused.device,
            provenance_id=provenance_id,
            provenance_mode=provenance_mode,
        )
        emb = self.prov_embed(ids).to(dtype=z_fused.dtype)
        gb = self.film_mlp(emb)
        gamma, beta = gb.chunk(2, dim=-1)
        scale = torch.tanh(self.mode_gate.to(dtype=z_fused.dtype))
        z_mod = z_fused * (1.0 + scale * torch.tanh(gamma)) + scale * beta
        return self.norm(z_mod)


class BlurPool2d(nn.Module):
    """
    Shift-equivariant 2D binomial low-pass anti-aliasing filter (Zhang, ICML 2019).
    Applies a fixed 3x3 separable [1, 2, 1]/4 kernel prior to spatial strided downsampling
    or max-pooling to suppress epidermal texture aliasing under sub-pixel face jitter.
    """

    def __init__(self, channels: int, stride: int = 2):
        super().__init__()
        self.channels = int(channels)
        self.stride = int(stride)
        k1d = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d)
        k2d = k2d / k2d.sum()
        self.register_buffer("filt", k2d.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing() and (x.shape[2] <= 2 or x.shape[3] <= 2):
            return F.avg_pool2d(x, kernel_size=self.stride, stride=self.stride) if self.stride > 1 else x
        orig_dtype = x.dtype
        # reflection_pad2d is unimplemented for float16/bfloat16 on several backends (CPU/MPS);
        # promote small projected feature maps to float32 for exact anti-aliasing and cast back.
        x_work = x.float() if (not torch.jit.is_tracing() and orig_dtype in (torch.float16, torch.bfloat16)) else x
        padded = F.pad(x_work, (1, 1, 1, 1), mode="reflect")
        out = F.conv2d(
            padded,
            self.filt.to(dtype=x_work.dtype, device=x_work.device),
            stride=self.stride,
            groups=self.channels,
        )
        return out.to(dtype=orig_dtype) if out.dtype != orig_dtype else out


def _pick_gn_groups(channels: int, target_groups: int = 8) -> int:
    for g in (target_groups, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class CoordinateAttention(nn.Module):
    """
    Coordinate Attention (Hou et al., CVPR 2021).
    Supports both DDP/B=1-invariant GroupNorm (`use_groupnorm=True`, used by CHRONOS V1/V1-Base)
    and legacy BatchNorm2d (`use_groupnorm=False`, exact compatibility with v0 checkpoints).
    """

    def __init__(self, in_channels: int, reduction: int = 16, use_groupnorm: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.reduction = reduction
        self.use_groupnorm = bool(use_groupnorm)
        mip = max(8, in_channels // reduction)

        self.conv1 = nn.Conv2d(in_channels, mip, kernel_size=1, stride=1, padding=0, bias=False)
        if self.use_groupnorm:
            self.bn1: nn.Module = nn.GroupNorm(num_groups=_pick_gn_groups(mip, 4), num_channels=mip)
        else:
            self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.SiLU()

        self.conv_h = nn.Conv2d(mip, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_w = nn.Conv2d(mip, in_channels, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing():
            if x.shape[2] <= 1 or x.shape[3] <= 1:
                return x

        identity = x
        _, _, h, _ = x.shape

        x_h = torch.mean(x, dim=3, keepdim=True)                        # (B, C, H, 1)
        x_w = torch.mean(x, dim=2, keepdim=True).permute(0, 1, 3, 2)    # (B, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)                                # (B, C, H + W, 1)
        y = self.act(self.bn1(self.conv1(y)))

        x_h_out = y[:, :, :h, :]                                        # (B, mip, H, 1)
        x_w_out = y[:, :, h:, :].permute(0, 1, 3, 2)                    # (B, mip, 1, W)

        a_h = torch.sigmoid(self.conv_h(x_h_out))                       # (B, C, H, 1)
        a_w = torch.sigmoid(self.conv_w(x_w_out))                       # (B, C, 1, W)

        return identity * a_h * a_w


class ChronosCrossScaleAttentionBlock(nn.Module):
    """
    Explicit Multi-Head Self-Attention + GRN-MLP Transformer block with zero-shock LayerScale
    and optional Stochastic Depth (drop_path).
    Implemented via explicit matmul/softmax (NO F.scaled_dot_product_attention) so ONNX opset 14/17,
    TorchScript, OpenVINO, Metal MPS FP16, and Apple CoreML MLProgram trace 100% cleanly.
    """

    def __init__(
        self,
        dim: int = 384,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        init_values: float = 1e-5,
        drop_path: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim={dim} must be divisible by num_heads={num_heads}"
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.drop_path_prob = float(max(0.0, min(0.8, drop_path)))

        self.norm1 = nn.LayerNorm(self.dim)
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim, bias=True)
        self.gamma1 = nn.Parameter(torch.full((self.dim,), float(init_values)))

        hidden_dim = int(round(self.dim * mlp_ratio))
        self.norm2 = nn.LayerNorm(self.dim)
        self.fc1 = nn.Linear(self.dim, hidden_dim)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, self.dim)
        self.gamma2 = nn.Parameter(torch.full((self.dim,), float(init_values)))

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path_prob <= 0.0 or not self.training or torch.jit.is_tracing():
            return x
        keep_prob = 1.0 - self.drop_path_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h_in = self.norm1(x)
        qkv = self.qkv(h_in).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_probs = F.softmax(attn.float(), dim=-1).to(dtype=q.dtype)
        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).reshape(b, n, d)
        x = x + self._drop_path(self.gamma1.to(dtype=x.dtype) * self.proj(attn_out))

        mlp_out = self.fc2(self.grn(self.act(self.fc1(self.norm2(x)))))
        x = x + self._drop_path(self.gamma2.to(dtype=x.dtype) * mlp_out)
        return x


class MultiScaleBiometricFusion(nn.Module):
    """
    Multi-Scale Biometric Feature Fusion supporting both:
    - Legacy v0 (`use_chronos_v1=False`): exact 271-key compatibility with trained v0 checkpoints.
    - CHRONOS-HybridNet V1 / V1-Base (`use_chronos_v1=True`):
      * GroupNorm CoordinateAttention + Cauchy-Lorentzian Bilateral Symmetry on Stage 2 & Stage 3
      * Anti-Aliased BlurPool2d before max-pool & cross-scale tokenization
      * Stage-4 Strictly Isolated Macro Global Self-Attention (zero gradient into Stage 2/3)
      * Multi-Layer Cross-Scale Global Self-Attention Transformer (3 blocks on V1-Base) over
        bilinear-aligned 7x7 (=49) tokens (100% ONNX opset 14+ / TorchScript / OpenVINO / MPS safe).
    """

    def __init__(
        self,
        in_channels: Tuple[int, int, int] = (192, 384, 768),
        proj_dim: int = 128,
        fused_dim: int = 512,
        use_coord_att: bool = True,
        use_chronos_v1: bool = False,
        cross_dim: int = 256,
        num_heads: int = 8,
        num_cross_layers: int = 2,
        mlp_ratio: float = 2.0,
        drop_path_rate: float = 0.0,
        hf_dim: int = 0,
        use_groupnorm_coord_att: Optional[bool] = None,
    ):
        super().__init__()
        c2, c3, c4 = in_channels
        self.proj_dim = int(proj_dim)
        self.fused_dim = int(fused_dim)
        self.macro_dim = int(proj_dim) * 2
        self.use_coord_att = bool(use_coord_att)
        self.use_chronos_v1 = bool(use_chronos_v1)
        self.cross_dim = int(cross_dim)
        self.num_cross_layers = int(num_cross_layers) if self.use_chronos_v1 else 0
        self.mlp_ratio = float(mlp_ratio)
        self.hf_dim = int(max(0, hf_dim))
        ca_gn = self.use_chronos_v1 if use_groupnorm_coord_att is None else bool(use_groupnorm_coord_att)
        self.use_groupnorm_coord_att = ca_gn

        self.coord_att2 = (
            CoordinateAttention(c2, reduction=16, use_groupnorm=ca_gn)
            if use_coord_att
            else nn.Identity()
        )
        self.coord_att3 = (
            CoordinateAttention(c3, reduction=16, use_groupnorm=ca_gn)
            if use_coord_att
            else nn.Identity()
        )

        # Learnable bilateral sagittal symmetry gates for Stage 2 & Stage 3
        self.sym_gate2 = nn.Parameter(torch.zeros(1, c2, 1, 1))
        self.sym_gate3 = nn.Parameter(torch.zeros(1, c3, 1, 1))

        self.proj2 = nn.Conv2d(c2, self.proj_dim, kernel_size=1, bias=False)
        self.proj3 = nn.Conv2d(c3, self.proj_dim, kernel_size=1, bias=False)
        self.proj4 = nn.Conv2d(c4, self.proj_dim, kernel_size=1, bias=False)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        if self.use_chronos_v1:
            self.blur_p2 = BlurPool2d(self.proj_dim, stride=2)
            self.blur_p3 = BlurPool2d(self.proj_dim, stride=2)
            self.blur_p4 = BlurPool2d(self.proj_dim, stride=1)

            s4_heads = 6 if (self.proj_dim % 6 == 0 and self.proj_dim >= 192) else (4 if self.proj_dim % 4 == 0 else 2)
            self.s4_pos_embed = nn.Parameter(torch.zeros(1, 49, self.proj_dim))
            self.s4_attn = ChronosCrossScaleAttentionBlock(
                dim=self.proj_dim,
                num_heads=s4_heads,
                mlp_ratio=mlp_ratio,
                init_values=1e-5,
                drop_path=drop_path_rate * 0.5,
            )

            self.cross_token_proj = nn.Conv2d(self.proj_dim * 3, self.cross_dim, kernel_size=1, bias=False)
            self.cross_pos_embed = nn.Parameter(torch.zeros(1, 49, self.cross_dim))
            n_blk = max(1, int(num_cross_layers))
            dpr = [drop_path_rate * (i + 1) / float(n_blk) for i in range(n_blk)] if drop_path_rate > 0.0 else [0.0] * n_blk
            self.cross_attn_blocks = nn.ModuleList([
                ChronosCrossScaleAttentionBlock(
                    dim=self.cross_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    init_values=1e-5,
                    drop_path=dpr[i],
                )
                for i in range(n_blk)
            ])
            self.cross_norm = nn.LayerNorm(self.cross_dim)
            concat_dim = self.proj_dim * 2 * 3 + self.cross_dim + self.hf_dim
        else:
            self.cross_attn_blocks = None
            concat_dim = self.proj_dim * 2 * 3 + self.hf_dim

        self.fusion = nn.Sequential(
            nn.Linear(concat_dim, self.fused_dim),
            nn.LayerNorm(self.fused_dim),
        )
        self.fusion_grn_block = nn.Sequential(
            nn.Linear(self.fused_dim, self.fused_dim),
            nn.GELU(),
            GlobalResponseNorm1d(self.fused_dim),
            nn.Linear(self.fused_dim, self.fused_dim),
        )
        self.fusion_norm = nn.LayerNorm(self.fused_dim)

    @staticmethod
    def _apply_bilateral_symmetry(feat: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if not torch.jit.is_tracing():
            if feat.ndim != 4 or feat.shape[3] <= 1:
                return feat
        feat_mirror = torch.flip(feat, dims=[3])
        diff = 0.5 * (feat_mirror - feat)
        scale = torch.abs(feat) + 0.25
        cauchy_w = 1.0 / (1.0 + (diff / scale) ** 2)
        return feat + torch.tanh(gate.to(dtype=feat.dtype)) * (diff * cauchy_w)

    @staticmethod
    def _align_to_7x7(feat: torch.Tensor) -> torch.Tensor:
        """Bilinear spatial alignment to 7x7 tokens (100% ONNX opset 14+ & MPS compatible for any input size)."""
        return F.interpolate(feat, size=(7, 7), mode="bilinear", align_corners=False)

    def _pool_stage_legacy(self, feat: torch.Tensor, proj: nn.Module) -> torch.Tensor:
        p = proj(feat.contiguous())
        avg_p = torch.flatten(self.avg_pool(p), 1)
        max_p = torch.flatten(self.max_pool(p), 1)
        return torch.cat([avg_p, max_p], dim=-1)

    def forward(
        self,
        stage2: torch.Tensor,
        stage3: torch.Tensor,
        stage4: torch.Tensor,
        z_hf: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stage2_enhanced = self._apply_bilateral_symmetry(self.coord_att2(stage2), self.sym_gate2)
        stage3_enhanced = self._apply_bilateral_symmetry(self.coord_att3(stage3), self.sym_gate3)

        if not self.use_chronos_v1:
            z2 = self._pool_stage_legacy(stage2_enhanced, self.proj2)
            z3 = self._pool_stage_legacy(stage3_enhanced, self.proj3)
            z4 = self._pool_stage_legacy(stage4, self.proj4)
            parts = [z2, z3, z4]
            if self.hf_dim > 0:
                if z_hf is None:
                    z_hf = torch.zeros((z4.shape[0], self.hf_dim), device=z4.device, dtype=z4.dtype)
                parts.append(z_hf.to(dtype=z4.dtype))
            z_base = self.fusion(torch.cat(parts, dim=-1))
            z_fused = self.fusion_norm(z_base + 0.25 * self.fusion_grn_block(z_base))
            return z_fused, z4

        p2 = self.proj2(stage2_enhanced.contiguous())
        p3 = self.proj3(stage3_enhanced.contiguous())
        p4 = self.proj4(stage4.contiguous())

        # Stage-4 strictly isolated macro global-local branch (touches ONLY stage4 -> zero grad into stage2/3)
        p4_tok = self._align_to_7x7(p4).flatten(2).transpose(1, 2)
        p4_global = torch.mean(self.s4_attn(p4_tok + self.s4_pos_embed.to(dtype=p4_tok.dtype)), dim=1)
        p4_avg = torch.flatten(self.avg_pool(p4), 1) + 0.25 * p4_global
        p4_max = torch.flatten(self.max_pool(self.blur_p4(p4)), 1)
        z4 = torch.cat([p4_avg, p4_max], dim=-1)

        # Anti-aliased local stage vectors
        p2_aa = self.blur_p2(p2)
        p3_aa = self.blur_p3(p3)
        z2 = torch.cat([torch.flatten(self.avg_pool(p2), 1), torch.flatten(self.max_pool(p2_aa), 1)], dim=-1)
        z3 = torch.cat([torch.flatten(self.avg_pool(p3), 1), torch.flatten(self.max_pool(p3_aa), 1)], dim=-1)

        # Cross-scale global self-attention over bilinear-aligned 7x7 spatial tokens
        t2 = self._align_to_7x7(p2_aa)
        t3 = self._align_to_7x7(p3_aa)
        t4 = self._align_to_7x7(p4)
        cross_map = self.cross_token_proj(torch.cat([t2, t3, t4], dim=1))
        tokens = cross_map.flatten(2).transpose(1, 2) + self.cross_pos_embed.to(dtype=cross_map.dtype)
        for blk in self.cross_attn_blocks:
            tokens = blk(tokens)
        z_global = self.cross_norm(torch.mean(tokens, dim=1))

        parts_v1 = [z2, z3, z4, z_global]
        if self.hf_dim > 0:
            if z_hf is None:
                z_hf = torch.zeros((z4.shape[0], self.hf_dim), device=z4.device, dtype=z4.dtype)
            parts_v1.append(z_hf.to(dtype=z4.dtype))
        z_base = self.fusion(torch.cat(parts_v1, dim=-1))
        z_fused = self.fusion_norm(z_base + 0.25 * self.fusion_grn_block(z_base))
        return z_fused, z4


class ConvNeXtV2BiometricHead(nn.Module):
    """Multi-task projection head for ConvNeXt representations."""

    def __init__(self, in_features: int = 512, in_macro: int = 256, num_age_bins: int = 101, reid_dim: int = 64):
        super().__init__()
        self.in_features = in_features
        self.in_macro = in_macro
        self.age_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_age_bins),
        )
        self.gender_head = nn.Sequential(
            nn.Linear(in_macro, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.reid_head = nn.Sequential(
            nn.Linear(in_macro, reid_dim),
            nn.LayerNorm(reid_dim),
        )

    def forward(
        self, feat: torch.Tensor | Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if isinstance(feat, (tuple, list)):
            z_fused, z4 = feat[0], feat[1]
        else:
            z_fused = feat
            z4 = feat[:, : self.in_macro] if feat.shape[-1] >= self.in_macro else feat

        age_logits = self.age_head(z_fused)
        gender_logit = self.gender_head(z4)
        log_var = self.uncertainty_head(z_fused)
        reid_emb = F.normalize(self.reid_head(z4), p=2, dim=-1)
        return age_logits, gender_logit, log_var, reid_emb


class MobileNetV4BiometricHead(nn.Module):
    """Lightweight projection head optimized for mobile/CPU inference."""

    def __init__(self, in_features: int = 256, num_age_bins: int = 101, reid_dim: int = 64):
        super().__init__()
        self.age_head = nn.Linear(in_features, num_age_bins)
        self.gender_head = nn.Linear(in_features, 1)
        self.uncertainty_head = nn.Linear(in_features, 1)
        self.reid_head = nn.Sequential(
            nn.Linear(in_features, reid_dim),
            nn.LayerNorm(reid_dim),
        )

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        age_logits = self.age_head(feat)
        gender_logit = self.gender_head(feat)
        log_var = self.uncertainty_head(feat)
        reid_emb = F.normalize(self.reid_head(feat), p=2, dim=-1)
        return age_logits, gender_logit, log_var, reid_emb


class FallbackStem(nn.Module):
    """Lightweight multi-stage ConvNeXt-V2-style feature extractor fallback if timm is unavailable."""

    def __init__(
        self,
        out_features: int = 256,
        stage_channels: Tuple[int, int, int] = (192, 384, 768),
    ):
        super().__init__()
        self.num_features = out_features
        self.stage_channels = stage_channels
        c2, c3, c4 = stage_channels

        self.stage1 = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1),   # 80x80
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),  # 40x40
            nn.BatchNorm2d(96),
            nn.SiLU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(96, c2, kernel_size=3, stride=2, padding=1),  # 20x20
            nn.BatchNorm2d(c2),
            nn.SiLU(),
            GlobalResponseNorm2d(c2),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1),  # 10x10
            nn.BatchNorm2d(c3),
            nn.SiLU(),
            GlobalResponseNorm2d(c3),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1),  # 5x5
            nn.BatchNorm2d(c4),
            nn.SiLU(),
            GlobalResponseNorm2d(c4),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        return s2, s3, s4


def _resolve_arch_variant(backbone_name: str, arch_variant: Optional[str]) -> str:
    if arch_variant is not None:
        v = str(arch_variant).strip().lower()
        if v in ("chronos_v2_base", "v2_base", "chronos_v2", "v2"):
            return "chronos_v2_base"
        if v in ("chronos_edge_cnn", "chronos_v2_edge", "edge_cnn", "edge_pure_cnn"):
            return "chronos_edge_cnn"
        if v in ("chronos_v1_base", "v1_base", "base"):
            return "chronos_v1_base"
        if v in ("chronos_v1", "chronos_v1_tiny", "v1", "chronos"):
            return "chronos_v1"
        return "legacy_v0"
    b = str(backbone_name or "").strip().lower()
    if b.startswith("chronos_v2") or b.startswith("chronos_hybridnet_v2"):
        return "chronos_v2_base"
    if b.startswith("chronos_edge") or b.startswith("convnextv2_pico") or b.startswith("repvit"):
        return "chronos_edge_cnn"
    if b.startswith("chronos") or b.startswith("convnextv2_base"):
        return "chronos_v1_base"
    return "legacy_v0"


class BiometricMultiTaskModel(nn.Module):
    """
    Unified Multi-Task Biometric Model supporting:
    - CHRONOS-HybridNet V2-Base (~95M params, `convnextv2_base.fcmae_ft_in22k_in1k`,
      ImageNet-aligned Retinex stem, High-Frequency Epidermal Wrinkle Branch,
      Provenance-Conditioned Dual-Mode Age Head, 3-layer Cross-Scale Attention, HSIC)
    - CHRONOS-EdgeCNN-V2 (~9-14M params, 100% Pure CNN: `convnextv2_pico` / `repvit_m1_5`,
      zero Transformer/col2im ops, High-Freq Wrinkle Branch + Provenance Dual-Mode Head)
    - CHRONOS-HybridNet V1-Base (~98.5M params, strict V1 checkpoint compatibility)
    - CHRONOS-HybridNet V1 (~31.4M params on `convnextv2_tiny` or teacher backbones)
    - Legacy v0 (`convnextv2_tiny` strict backward compatibility for existing 59 MB checkpoint).
    """

    def __init__(
        self,
        backbone_name: str = "convnextv2_tiny",
        num_age_bins: int = 101,
        reid_dim: Optional[int] = None,
        pretrained: bool = False,
        drop_path_rate: float = 0.0,
        use_photometric_stem: bool = True,
        arch_variant: Optional[str] = None,
        proj_dim: Optional[int] = None,
        fused_dim: Optional[int] = None,
        cross_dim: Optional[int] = None,
        num_cross_layers: Optional[int] = None,
        mlp_ratio: Optional[float] = None,
        use_high_freq_branch: Optional[bool] = None,
        hf_dim: Optional[int] = None,
        use_provenance_head: Optional[bool] = None,
        align_imagenet_norm: Optional[bool] = None,
    ):
        super().__init__()
        resolved_variant = _resolve_arch_variant(backbone_name, arch_variant)
        self.arch_variant = resolved_variant
        self.is_chronos_v2 = resolved_variant == "chronos_v2_base"
        self.is_edge_cnn = resolved_variant == "chronos_edge_cnn"
        self.use_chronos_v1 = resolved_variant in ("chronos_v1", "chronos_v1_base", "chronos_v2_base")
        self.is_chronos_base = resolved_variant in ("chronos_v1_base", "chronos_v2_base")

        # Map generic shorthand names (pin RepViT-M1.5 strictly to dist_450e_in1k, never bare/dist_in1k!)
        actual_name = str(backbone_name)
        if actual_name in ("chronos", "chronos_v1_base", "chronos_hybridnet_v1_base", "chronos_v2", "chronos_v2_base", "chronos_hybridnet_v2_base"):
            actual_name = "convnextv2_base.fcmae_ft_in22k_in1k"
        elif actual_name in ("chronos_edge_cnn", "chronos_edge_pico"):
            actual_name = "convnextv2_pico.fcmae_ft_in1k"
        elif actual_name in ("chronos_edge_repvit", "repvit_m1_5", "repvit_m1_5.dist_in1k"):
            actual_name = "repvit_m1_5.dist_450e_in1k"
        elif actual_name == "mobilenetv4":
            actual_name = "mobilenetv4_conv_medium"
        elif actual_name == "convnextv2":
            actual_name = "convnextv2_tiny"

        self.backbone_name = str(backbone_name)
        self.timm_backbone_name = actual_name
        self.num_age_bins = int(num_age_bins)
        self.num_age_intervals = NUM_FINE_AGE_INTERVALS
        if reid_dim is None:
            self.reid_dim = 128 if (self.is_chronos_base or self.is_edge_cnn) else 64
        else:
            self.reid_dim = int(reid_dim)
        self.use_photometric_stem = bool(use_photometric_stem)
        self.use_high_freq_branch = bool(
            (self.is_chronos_v2 or self.is_edge_cnn) if use_high_freq_branch is None else use_high_freq_branch
        )
        self.use_provenance_head = bool(
            (self.is_chronos_v2 or self.is_edge_cnn) if use_provenance_head is None else use_provenance_head
        )
        self.align_imagenet_norm = bool(
            (self.is_chronos_v2 or self.is_edge_cnn) if align_imagenet_norm is None else align_imagenet_norm
        )

        # Variant-specific fusion geometry
        if self.is_chronos_v2:
            eff_proj_dim = int(proj_dim) if proj_dim is not None else 192
            eff_fused_dim = int(fused_dim) if fused_dim is not None else 768
            eff_cross_dim = int(cross_dim) if cross_dim is not None else 384
            eff_num_heads = 8 if eff_cross_dim % 8 == 0 else 4
            eff_num_layers = int(num_cross_layers) if num_cross_layers is not None else 3
            eff_mlp_ratio = float(mlp_ratio) if mlp_ratio is not None else 3.0
            eff_hf_dim = int(hf_dim) if hf_dim is not None else (128 if self.use_high_freq_branch else 0)
        elif self.is_edge_cnn:
            eff_proj_dim = int(proj_dim) if proj_dim is not None else 128
            eff_fused_dim = int(fused_dim) if fused_dim is not None else 384
            eff_cross_dim = 0
            eff_num_heads = 4
            eff_num_layers = 0
            eff_mlp_ratio = 2.0
            eff_hf_dim = int(hf_dim) if hf_dim is not None else (64 if self.use_high_freq_branch else 0)
        elif self.is_chronos_base:
            eff_proj_dim = int(proj_dim) if proj_dim is not None else 192
            eff_fused_dim = int(fused_dim) if fused_dim is not None else 768
            eff_cross_dim = int(cross_dim) if cross_dim is not None else 384
            eff_num_heads = 8 if eff_cross_dim % 8 == 0 else 4
            eff_num_layers = int(num_cross_layers) if num_cross_layers is not None else 3
            eff_mlp_ratio = float(mlp_ratio) if mlp_ratio is not None else 4.0
            eff_hf_dim = int(hf_dim) if hf_dim is not None else (128 if self.use_high_freq_branch else 0)
        elif self.use_chronos_v1:
            eff_proj_dim = int(proj_dim) if proj_dim is not None else 128
            eff_fused_dim = int(fused_dim) if fused_dim is not None else 512
            eff_cross_dim = int(cross_dim) if cross_dim is not None else 256
            eff_num_heads = 8 if eff_cross_dim % 8 == 0 else 4
            eff_num_layers = int(num_cross_layers) if num_cross_layers is not None else 2
            eff_mlp_ratio = float(mlp_ratio) if mlp_ratio is not None else 2.0
            eff_hf_dim = int(hf_dim) if hf_dim is not None else (64 if self.use_high_freq_branch else 0)
        else:
            eff_proj_dim = int(proj_dim) if proj_dim is not None else 128
            eff_fused_dim = int(fused_dim) if fused_dim is not None else 512
            eff_cross_dim = 0
            eff_num_heads = 8
            eff_num_layers = 0
            eff_mlp_ratio = 2.0
            eff_hf_dim = int(hf_dim) if hf_dim is not None else (64 if self.use_high_freq_branch else 0)

        self.hf_dim = int(eff_hf_dim) if self.use_high_freq_branch else 0
        if self.use_photometric_stem:
            self.photometric_stem: nn.Module = PhotometricRetinexStem(
                channels=3, align_imagenet_norm=self.align_imagenet_norm
            )
        elif self.align_imagenet_norm:
            self.photometric_stem = ImageNetAffineNorm()
        else:
            self.photometric_stem = nn.Identity()
        if self.use_high_freq_branch and self.hf_dim > 0:
            self.high_freq_branch: Optional[nn.Module] = EpidermalHighFreqBranch(
                out_dim=self.hf_dim,
                base_channels=32 if self.hf_dim >= 96 else 24,
            )
        else:
            self.high_freq_branch = None

        # Initialize backbone with multi-stage feature extraction
        default_stage_ch: Tuple[int, int, int] = (
            (256, 512, 1024)
            if self.is_chronos_base
            else ((128, 256, 512) if self.is_edge_cnn else (192, 384, 768))
        )
        stage_channels: Tuple[int, int, int] = default_stage_ch
        self.stage_channels_all: List[int] = list(stage_channels)
        self._backbone_may_be_nhwc: bool = any(
            tok in actual_name.lower() for tok in ("swin", "caformer", "eva", "vit")
        )

        if timm is not None:
            created = None
            candidate_names = [actual_name]
            # Never strip `.dist_450e_in1k` from repvit_m1_5 (bare `repvit_m1_5` silently downgrades to dist_300e_in1k)
            if "." in actual_name and not actual_name.startswith("repvit_m1_5."):
                candidate_names.append(actual_name.split(".", 1)[0])
            for cand in candidate_names:
                try:
                    timm_kwargs: Dict[str, Any] = {"pretrained": pretrained, "features_only": True}
                    if drop_path_rate > 0.0:
                        timm_kwargs["drop_path_rate"] = drop_path_rate
                    try:
                        created = timm.create_model(cand, **timm_kwargs)
                    except Exception:
                        created = timm.create_model(cand, pretrained=pretrained, features_only=True)
                    self.timm_backbone_name = cand
                    break
                except Exception:
                    created = None
            if created is not None:
                self.backbone: nn.Module = created
                ch = list(self.backbone.feature_info.channels())
                self.stage_channels_all = ch
                if len(ch) >= 3:
                    stage_channels = (ch[-3], ch[-2], ch[-1])
                elif len(ch) == 2:
                    stage_channels = (ch[0], ch[0], ch[1])
                else:
                    stage_channels = (ch[0], ch[0], ch[0])
            else:
                self.backbone = FallbackStem(stage_channels=stage_channels)
        else:
            self.backbone = FallbackStem(stage_channels=stage_channels)

        self.stage_channels = stage_channels
        self.fusion = MultiScaleBiometricFusion(
            in_channels=stage_channels,
            proj_dim=eff_proj_dim,
            fused_dim=eff_fused_dim,
            use_coord_att=True,
            use_chronos_v1=self.use_chronos_v1,
            cross_dim=eff_cross_dim if self.use_chronos_v1 else 256,
            num_heads=eff_num_heads,
            num_cross_layers=eff_num_layers if self.use_chronos_v1 else 2,
            mlp_ratio=eff_mlp_ratio,
            drop_path_rate=drop_path_rate if self.use_chronos_v1 else 0.0,
            hf_dim=self.hf_dim,
            use_groupnorm_coord_att=True if (self.use_chronos_v1 or self.is_edge_cnn) else False,
        )
        self.in_features = eff_fused_dim
        self.macro_features = eff_proj_dim * 2
        self.num_cross_layers = eff_num_layers
        self.cross_dim = eff_cross_dim

        # Register partition matrix (K, 23) and bin vector (K,) as buffers for zero-overhead execution
        self.register_buffer("age_bins_vec", torch.arange(self.num_age_bins, dtype=torch.float32))
        self.register_buffer("fine_interval_partition", _build_fine_interval_partition_matrix(self.num_age_bins))

        iv_hidden = 256 if self.is_chronos_base else 192
        age_hidden = 384 if self.is_chronos_base else 256
        gen_hidden = 192 if self.is_chronos_base else 128
        unc_hidden = 96 if self.is_chronos_base else 64

        # Head 1A: Coarse-to-Fine 23-Bracket Biological Age Interval Head (receives z_fused)
        self.age_interval_head = nn.Sequential(
            nn.Linear(self.in_features, iv_hidden),
            nn.SiLU(),
            GlobalResponseNorm1d(iv_hidden),
            nn.Linear(iv_hidden, NUM_FINE_AGE_INTERVALS),
        )
        self.hier_interval_scale = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))

        # Head 1B: 101-bin continuous Age LDL Head (receives z_fused)
        self.age_ldl_head = nn.Sequential(
            nn.Linear(self.in_features, age_hidden),
            nn.SiLU(),
            GlobalResponseNorm1d(age_hidden),
            nn.Linear(age_hidden, self.num_age_bins),
        )

        # Head 2: Gender Classification Head (receives ONLY z4: macro craniofacial invariance)
        self.gender_head = nn.Sequential(
            nn.Linear(self.macro_features, gen_hidden),
            nn.SiLU(),
            GlobalResponseNorm1d(gen_hidden),
            nn.Linear(gen_hidden, 1),
        )

        # Head 3: Aleatoric Heteroscedastic Uncertainty Head: log(sigma^2) (receives z_fused)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(self.in_features, unc_hidden),
            nn.SiLU(),
            nn.Linear(unc_hidden, 1),
        )

        # Head 4: Re-ID Identity Appearance Embedding Head (receives ONLY z4)
        self.reid_head = nn.Sequential(
            nn.Linear(self.macro_features, self.reid_dim),
            nn.LayerNorm(self.reid_dim),
        )

        # Orthogonal morphological projection for V1 compatibility (V2 uses direct HSIC on (z_fused, z_id))
        if self.use_chronos_v1 and not self.is_chronos_v2:
            self.morph_orth_proj: Optional[nn.Module] = nn.Linear(self.in_features, self.reid_dim, bias=False)
        else:
            self.morph_orth_proj = None

        # Provenance-Conditioned Dual-Mode Age Adapter (Chronological DOB vs Apparent Perceived Age)
        if self.use_provenance_head:
            self.provenance_adapter: Optional[ProvenanceDualModeAdapter] = ProvenanceDualModeAdapter(
                fused_dim=self.in_features, embed_dim=64, mode_dropout_prob=0.10
            )
        else:
            self.provenance_adapter = None

        # Optional post-hoc temperature calibration scalars (populated from sharded manifest metadata;
        # stored as plain floats so state_dict keys stay 100% strict=True compatible across all checkpoints).
        self.age_temperature: float = 1.0
        self.gender_temperature: float = 1.0
        self.gender_bias: float = 0.0
        self.default_provenance_mode: str = "chronological"
        self._is_reparameterized: bool = False

    def reparameterize(self) -> "BiometricMultiTaskModel":
        """
        Fuses multi-branch RepViT / FastViT / MobileOne inference blocks cleanly into single-branch
        deploy convolutions before ONNX/OpenVINO/sharded export. Safe no-op on non-reparam backbones.
        """
        if self._is_reparameterized:
            return self
        bb = getattr(self, "backbone", None)
        if bb is not None:
            done = False
            try:
                from timm.utils.model import reparameterize_model as _timm_reparam

                self.backbone = _timm_reparam(bb, inplace=True)
                done = True
            except Exception:
                pass
            if not done:
                for mod in bb.modules():
                    if hasattr(mod, "fuse") and callable(mod.fuse):
                        try:
                            mod.fuse()
                        except Exception:
                            pass
                    elif hasattr(mod, "switch_to_deploy") and callable(mod.switch_to_deploy):
                        try:
                            mod.switch_to_deploy()
                        except Exception:
                            pass
                    elif hasattr(mod, "reparameterize") and callable(mod.reparameterize) and mod is not self:
                        try:
                            mod.reparameterize()
                        except Exception:
                            pass
        self._is_reparameterized = True
        return self

    @property
    def model_config(self) -> Dict[str, Any]:
        """Returns serializable architecture configuration for checkpoint persistence."""
        cross_blocks = getattr(self.fusion, "cross_attn_blocks", None)
        cfg: Dict[str, Any] = {
            "backbone_name": self.backbone_name,
            "timm_backbone_name": self.timm_backbone_name,
            "arch_variant": self.arch_variant,
            "num_age_bins": self.num_age_bins,
            "reid_dim": self.reid_dim,
            "proj_dim": int(self.fusion.proj_dim),
            "fused_dim": int(self.fusion.fused_dim),
            "cross_dim": int(self.fusion.cross_dim),
            "num_cross_layers": int(len(cross_blocks)) if cross_blocks is not None else 0,
            "mlp_ratio": float(getattr(self.fusion, "mlp_ratio", 2.0)),
            "use_photometric_stem": bool(self.use_photometric_stem),
            "reparameterized": bool(self._is_reparameterized),
        }
        if self.use_high_freq_branch or self.use_provenance_head or self.align_imagenet_norm:
            cfg["use_high_freq_branch"] = bool(self.use_high_freq_branch)
            cfg["hf_dim"] = int(self.hf_dim)
            cfg["use_provenance_head"] = bool(self.use_provenance_head)
            cfg["align_imagenet_norm"] = bool(self.align_imagenet_norm)
        return cfg

    def save_sharded(
        self,
        output_dir: str | Path,
        max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
        dtype: Optional[torch.dtype] = torch.float16,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Persists model weights as SHA-256 verified < 100 MiB shards (`part_00.pt`, ... + `manifest.json`)."""
        meta = dict(metadata or {})
        meta.setdefault("architecture_name", MODEL_ARCHITECTURE_NAME if self.is_chronos_base else self.arch_variant)
        meta.setdefault("backbone_name", self.backbone_name)
        meta.setdefault("timm_backbone_name", self.timm_backbone_name)
        meta.setdefault("reparameterized", bool(self._is_reparameterized))
        return save_sharded_checkpoint(
            self.state_dict(),
            output_dir=output_dir,
            max_shard_bytes=max_shard_bytes,
            dtype=dtype,
            metadata=meta,
            model_config=self.model_config,
        )

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        map_location: str | torch.device = "cpu",
        verify_sha256: bool = True,
        strict: bool = True,
    ) -> Tuple["BiometricMultiTaskModel", Dict[str, Any]]:
        """Instantiates and loads any legacy v0, CHRONOS V1, or sharded CHRONOS V1-Base checkpoint."""
        model, meta = build_model_from_checkpoint(
            path, map_location=map_location, verify_sha256=verify_sha256, strict=strict
        )
        assert isinstance(model, BiometricMultiTaskModel)
        return model, meta

    @staticmethod
    def _safe_postproc_dtype(dtype: torch.dtype) -> torch.dtype:
        """Promotes low-precision FP16/BF16 to FP32 while preserving FP32 and FP64."""
        return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

    @staticmethod
    def _focused_expected_age_torch(
        age_probs: torch.Tensor,
        age_bins_cast: torch.Tensor,
        is_training: bool = False,
    ) -> torch.Tensor:
        """
        Single canonical linear BC-LDL expectation E[age] = sum_k p_k * k in FP32 (preserving FP64).
        Unified identically across training, validation, temperature calibration, PyTorch eval,
        MPS, ONNX, and OpenVINO deployment (P0-6 / P0-13: zero train/eval decoder skew).
        """
        _ = is_training
        work_dtype = BiometricMultiTaskModel._safe_postproc_dtype(age_probs.dtype)
        probs_f = age_probs.to(dtype=work_dtype)
        probs_f = probs_f / torch.clamp(probs_f.sum(dim=-1, keepdim=True), min=1e-6)
        bins_f = age_bins_cast.to(device=probs_f.device, dtype=work_dtype)
        return torch.sum(probs_f * bins_f, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        return_dict: Optional[bool] = None,
        provenance_id: Optional[torch.Tensor] = None,
        provenance_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_hf = self.high_freq_branch(x) if self.high_freq_branch is not None else None
        x_photo = self.photometric_stem(x)

        if isinstance(self.backbone, FallbackStem):
            s2, s3, s4 = self.backbone(x_photo)
        else:
            raw_feats = self.backbone(x_photo)
            if isinstance(raw_feats, (list, tuple)):
                if self._backbone_may_be_nhwc:
                    feats = []
                    for idx_f, ft in enumerate(raw_feats):
                        if (
                            ft.ndim == 4
                            and idx_f < len(self.stage_channels_all)
                            and ft.shape[1] != self.stage_channels_all[idx_f]
                            and ft.shape[-1] == self.stage_channels_all[idx_f]
                        ):
                            ft = ft.permute(0, 3, 1, 2).contiguous()
                        feats.append(ft)
                else:
                    feats = list(raw_feats)
                if len(feats) >= 3:
                    s2, s3, s4 = feats[-3], feats[-2], feats[-1]
                elif len(feats) == 2:
                    s2, s3, s4 = feats[0], feats[0], feats[1]
                else:
                    s2 = s3 = s4 = feats[0]
            else:
                s2 = s3 = s4 = raw_feats

        z_fused, z4 = self.fusion(s2, s3, s4, z_hf=z_hf)
        if self.provenance_adapter is not None:
            eff_mode = provenance_mode if provenance_mode is not None else self.default_provenance_mode
            z_age = self.provenance_adapter(z_fused, provenance_id=provenance_id, provenance_mode=eff_mode)
        else:
            z_age = z_fused

        fine_age_logits_raw = self.age_ldl_head(z_age)
        interval_logits_raw = self.age_interval_head(z_age)
        post_dtype = self._safe_postproc_dtype(fine_age_logits_raw.dtype)
        fine_age_logits = fine_age_logits_raw.to(dtype=post_dtype)
        interval_logits = interval_logits_raw.to(dtype=post_dtype)

        if self.num_age_bins == 101:
            fine_interval_log_prior = F.log_softmax(interval_logits, dim=-1)
            part_mat = self.fine_interval_partition.to(device=fine_interval_log_prior.device, dtype=post_dtype)
            lifted_interval_prior = torch.matmul(fine_interval_log_prior, part_mat.t())
            scale = F.softplus(self.hier_interval_scale.to(dtype=post_dtype))
            age_logits = fine_age_logits + scale * lifted_interval_prior
        else:
            age_logits = fine_age_logits

        gender_logit = self.gender_head(z4).squeeze(-1).to(dtype=post_dtype)

        if not self.training:
            t_age = float(getattr(self, "age_temperature", 1.0))
            if abs(t_age - 1.0) > 1e-6 and t_age > 0.0:
                age_logits = age_logits / t_age
            b_gen = float(getattr(self, "gender_bias", 0.0))
            if abs(b_gen) > 1e-6:
                gender_logit = gender_logit + b_gen
            t_gen = float(getattr(self, "gender_temperature", 1.0))
            if abs(t_gen - 1.0) > 1e-6 and t_gen > 0.0:
                gender_logit = gender_logit / t_gen

        age_probs = F.softmax(age_logits, dim=-1)
        age_interval_head_probs = F.softmax(interval_logits, dim=-1)
        gender_prob = torch.sigmoid(gender_logit)

        raw_log_var = self.uncertainty_head(z_age).squeeze(-1).to(dtype=post_dtype)
        log_var = soft_bound_log_variance(raw_log_var, min_log_var=-6.0, max_log_var=5.0)
        aleatoric_std = torch.exp(0.5 * log_var)

        reid_emb = F.normalize(self.reid_head(z4).to(dtype=post_dtype), p=2, dim=-1, eps=1e-6)

        # Export compatibility: return 4-tuple for direct TorchScript/ONNX tracing unless return_dict=True explicitly
        if (torch.jit.is_tracing() and return_dict is not True) or return_dict is False:
            return age_logits, gender_logit, log_var, reid_emb

        age_bins_cast = self.age_bins_vec.to(device=age_probs.device, dtype=post_dtype)
        expected_age = self._focused_expected_age_torch(
            age_probs, age_bins_cast, is_training=self.training
        )

        # Direct calibrated BC-LDL integration onto the 23 intervals (zero sigma=1.6 distortion!)
        part_mat_probs = self.fine_interval_partition.to(device=age_probs.device, dtype=post_dtype)
        age_interval_probs = torch.matmul(age_probs, part_mat_probs)
        age_interval_probs = age_interval_probs / torch.clamp(
            age_interval_probs.sum(dim=-1, keepdim=True), min=1e-6
        )
        age_interval_idx = torch.argmax(age_interval_probs, dim=-1)

        out: Dict[str, torch.Tensor] = {
            "age_logits": age_logits,
            "age_probs": age_probs,
            "age_ldl": age_probs,
            "fine_interval_logits": interval_logits,
            "age_interval_logits": interval_logits,
            "age_interval_head_probs": age_interval_head_probs,
            "age_interval_probs": age_interval_probs,
            "age_interval_idx": age_interval_idx,
            "expected_age": expected_age,
            "age_expected": expected_age,
            "gender_logit": gender_logit,
            "gender_prob": gender_prob,
            "raw_log_variance": raw_log_var,
            "log_variance": log_var,
            "aleatoric_std": aleatoric_std,
            "reid_embedding": reid_emb,
            "z_morph": z_fused.to(dtype=post_dtype),
            "z_id": reid_emb,
            "features": z_fused.to(dtype=post_dtype),
            "z4": z4.to(dtype=post_dtype),
        }
        if z_hf is not None:
            out["z_hf"] = z_hf.to(dtype=post_dtype)
        if self.training:
            out["s4_feat"] = s4
        if self.morph_orth_proj is not None:
            out["z_morph_orth"] = F.normalize(
                self.morph_orth_proj(z_fused).to(dtype=post_dtype), p=2, dim=-1, eps=1e-6
            )
        return out

    @torch.no_grad()
    def predict_smooth(
        self,
        x: torch.Tensor,
        enable_flip_tta: bool = True,
        return_interval_probs: Optional[bool] = None,
        provenance_id: Optional[torch.Tensor] = None,
        provenance_mode: Optional[str] = None,
    ):
        """
        Smooth, illumination-and-pose-compensated inference via single-batch Bilateral Flip
        Test-Time Ensembling (Flip-TTA). Executes [x, flip(x)] in one fused GPU/CPU batch
        to cancel directional lighting shadows and out-of-plane yaw bias.
        """
        if not enable_flip_tta:
            out_single = self.forward(
                x, return_dict=True, provenance_id=provenance_id, provenance_mode=provenance_mode
            )
            assert isinstance(out_single, dict)
            out_single["epistemic_std"] = torch.zeros_like(out_single["aleatoric_std"])
            out_single["total_std"] = out_single["aleatoric_std"]
            if return_interval_probs is False:
                return (
                    out_single["gender_prob"],
                    out_single["expected_age"],
                    out_single["total_std"],
                    out_single["reid_embedding"],
                )
            if return_interval_probs is True:
                return (
                    out_single["gender_prob"],
                    out_single["expected_age"],
                    out_single["total_std"],
                    out_single["reid_embedding"],
                    out_single["age_interval_probs"],
                )
            return out_single

        B = x.shape[0]
        x_flip = torch.flip(x, dims=[3])
        x_cat = torch.cat([x, x_flip], dim=0)
        prov_cat = None
        if provenance_id is not None:
            p_base = provenance_id.reshape(-1)
            if p_base.numel() == 1 and B > 1:
                p_base = p_base.expand(B)
            prov_cat = torch.cat([p_base, p_base], dim=0)
        out_cat = self.forward(
            x_cat, return_dict=True, provenance_id=prov_cat, provenance_mode=provenance_mode
        )
        assert isinstance(out_cat, dict)

        post_dtype = self._safe_postproc_dtype(out_cat["age_probs"].dtype)
        age_probs = 0.5 * (
            out_cat["age_probs"][:B].to(dtype=post_dtype) + out_cat["age_probs"][B:].to(dtype=post_dtype)
        )
        age_probs = age_probs / torch.clamp(age_probs.sum(dim=-1, keepdim=True), min=1e-6)
        age_logits = torch.log(torch.clamp(age_probs, min=1e-6))
        age_bins_cast = self.age_bins_vec.to(device=age_probs.device, dtype=post_dtype)
        expected_age = self._focused_expected_age_torch(
            age_probs, age_bins_cast, is_training=False
        )

        fine_iv_logits = 0.5 * (
            out_cat["age_interval_logits"][:B].to(dtype=post_dtype)
            + out_cat["age_interval_logits"][B:].to(dtype=post_dtype)
        )
        age_interval_head_probs = 0.5 * (
            out_cat["age_interval_head_probs"][:B].to(dtype=post_dtype)
            + out_cat["age_interval_head_probs"][B:].to(dtype=post_dtype)
        )
        part_mat_probs = self.fine_interval_partition.to(device=age_probs.device, dtype=post_dtype)
        age_interval_probs = torch.matmul(age_probs, part_mat_probs)
        age_interval_probs = age_interval_probs / torch.clamp(
            age_interval_probs.sum(dim=-1, keepdim=True), min=1e-6
        )
        age_interval_idx = torch.argmax(age_interval_probs, dim=-1)

        g_orig = out_cat["gender_logit"][:B].to(dtype=post_dtype)
        g_flip = out_cat["gender_logit"][B:].to(dtype=post_dtype)
        gender_logit = 0.5 * (g_orig + g_flip)
        gender_prob = torch.sigmoid(gender_logit)

        std_orig = out_cat["aleatoric_std"][:B].to(dtype=post_dtype)
        std_flip = out_cat["aleatoric_std"][B:].to(dtype=post_dtype)
        var_orig = std_orig ** 2
        var_flip = std_flip ** 2
        aleatoric_std = 0.5 * (std_orig + std_flip)
        epistemic_age_diff = 0.5 * torch.abs(
            out_cat["expected_age"][:B].to(dtype=post_dtype)
            - out_cat["expected_age"][B:].to(dtype=post_dtype)
        )
        w_half = x.shape[3] // 2
        if w_half > 0:
            x_f = x.to(dtype=post_dtype)
            left_half = x_f[:, :, :, :w_half]
            right_half = torch.flip(x_f[:, :, :, -w_half:], dims=[3])
            hemiface_var_gap = torch.abs(
                torch.var(left_half, dim=(1, 2, 3), unbiased=False)
                - torch.var(right_half, dim=(1, 2, 3), unbiased=False)
            )
            bilateral_penalty = 0.50 * hemiface_var_gap
        else:
            bilateral_penalty = torch.zeros_like(aleatoric_std)
        epistemic_std = torch.sqrt(epistemic_age_diff ** 2 + bilateral_penalty ** 2)
        gender_disagreement = 0.05 * ((g_orig - g_flip) ** 2)
        disagreement_var = (epistemic_std ** 2) + gender_disagreement
        total_var = 0.5 * (var_orig + var_flip) + disagreement_var
        total_std = torch.sqrt(torch.clamp(total_var, min=1e-6))
        log_var = torch.log(torch.clamp(total_var, min=1e-6))

        reid_emb = F.normalize(
            0.5 * (
                out_cat["reid_embedding"][:B].to(dtype=post_dtype)
                + out_cat["reid_embedding"][B:].to(dtype=post_dtype)
            ),
            p=2,
            dim=-1,
            eps=1e-6,
        )

        res: Dict[str, torch.Tensor] = {
            "age_logits": age_logits,
            "age_logits_orig": out_cat["age_logits"][:B].to(dtype=post_dtype),
            "age_logits_flip": out_cat["age_logits"][B:].to(dtype=post_dtype),
            "age_probs": age_probs,
            "age_ldl": age_probs,
            "fine_interval_logits": fine_iv_logits,
            "age_interval_logits": fine_iv_logits,
            "age_interval_head_probs": age_interval_head_probs,
            "age_interval_probs": age_interval_probs,
            "age_interval_idx": age_interval_idx,
            "expected_age": expected_age,
            "age_expected": expected_age,
            "gender_logit": gender_logit,
            "gender_logit_orig": g_orig,
            "gender_logit_flip": g_flip,
            "gender_prob": gender_prob,
            "log_variance": log_var,
            "aleatoric_std": aleatoric_std,
            "epistemic_std": epistemic_std,
            "total_std": total_std,
            "reid_embedding": reid_emb,
            "z_morph": 0.5 * (out_cat["z_morph"][:B] + out_cat["z_morph"][B:]),
            "z_id": reid_emb,
            "features": 0.5 * (out_cat["features"][:B] + out_cat["features"][B:]),
            "z4": 0.5 * (out_cat["z4"][:B] + out_cat["z4"][B:]),
        }
        if "z_hf" in out_cat:
            res["z_hf"] = 0.5 * (out_cat["z_hf"][:B] + out_cat["z_hf"][B:])
        if "z_morph_orth" in out_cat:
            res["z_morph_orth"] = F.normalize(
                0.5 * (out_cat["z_morph_orth"][:B] + out_cat["z_morph_orth"][B:]),
                p=2,
                dim=-1,
                eps=1e-6,
            )

        if return_interval_probs is False:
            return (
                res["gender_prob"],
                res["expected_age"],
                res["total_std"],
                res["reid_embedding"],
            )
        if return_interval_probs is True:
            return (
                res["gender_prob"],
                res["expected_age"],
                res["total_std"],
                res["reid_embedding"],
                res["age_interval_probs"],
            )
        return res


class ChronosHybridNetV1Base(BiometricMultiTaskModel):
    """
    Flagship CHRONOS-HybridNet V1-Base (~98.5M parameters):
    - Backbone: convnextv2_base.fcmae_ft_in22k_in1k [128, 256, 512, 1024]
    - 3-Layer Cross-Scale Global Self-Attention (d=384, 8 heads, MLP ratio 4.0)
    - Stage-4 Isolated Macro Attention + 128-D orthogonal z_morph _|_ z_id space
    - Stochastic Depth drop_path_rate=0.30 (training)
    """

    def __init__(
        self,
        backbone_name: str = "convnextv2_base.fcmae_ft_in22k_in1k",
        num_age_bins: int = 101,
        reid_dim: int = 128,
        pretrained: bool = False,
        drop_path_rate: float = 0.30,
        use_photometric_stem: bool = True,
    ):
        super().__init__(
            backbone_name=backbone_name,
            num_age_bins=num_age_bins,
            reid_dim=reid_dim,
            pretrained=pretrained,
            drop_path_rate=drop_path_rate,
            use_photometric_stem=use_photometric_stem,
            arch_variant="chronos_v1_base",
        )


class ChronosHybridNetV2Base(BiometricMultiTaskModel):
    """
    Flagship CHRONOS-HybridNet V2-Base (~95M parameters):
    - Backbone: convnextv2_base.fcmae_ft_in22k_in1k [128, 256, 512, 1024]
    - ImageNet-aligned PhotometricRetinexStem + High-Frequency Epidermal Wrinkle Branch
    - Provenance-Conditioned Dual-Mode Age Head (Chronological DOB vs Apparent Age)
    - 3-Layer Cross-Scale Global Self-Attention (d=384, 8 heads, MLP ratio 3.0)
    - Stage-4 Isolated Macro Attention + direct HSIC identity disentanglement on (z_fused, z_id)
    """

    def __init__(
        self,
        backbone_name: str = "convnextv2_base.fcmae_ft_in22k_in1k",
        num_age_bins: int = 101,
        reid_dim: int = 128,
        pretrained: bool = False,
        drop_path_rate: float = 0.30,
        use_photometric_stem: bool = True,
    ):
        super().__init__(
            backbone_name=backbone_name,
            num_age_bins=num_age_bins,
            reid_dim=reid_dim,
            pretrained=pretrained,
            drop_path_rate=drop_path_rate,
            use_photometric_stem=use_photometric_stem,
            arch_variant="chronos_v2_base",
        )


class ChronosEdgeCNN(BiometricMultiTaskModel):
    """
    Edge Pure-CNN CHRONOS-EdgeCNN-V2 (~9-14M parameters, 100% Pure CNN, zero Transformer/col2im):
    - Supports `convnextv2_pico.fcmae_ft_in1k` (~9.1M) and `repvit_m1_5.dist_450e_in1k` (~14M)
    - ImageNet-aligned PhotometricRetinexStem + High-Frequency Epidermal Wrinkle Branch
    - Provenance-Conditioned Dual-Mode Age Head + canonical linear BC-LDL decoder
    """

    def __init__(
        self,
        backbone_name: str = "convnextv2_pico.fcmae_ft_in1k",
        num_age_bins: int = 101,
        reid_dim: int = 128,
        pretrained: bool = False,
        drop_path_rate: float = 0.15,
        use_photometric_stem: bool = True,
    ):
        super().__init__(
            backbone_name=backbone_name,
            num_age_bins=num_age_bins,
            reid_dim=reid_dim,
            pretrained=pretrained,
            drop_path_rate=drop_path_rate,
            use_photometric_stem=use_photometric_stem,
            arch_variant="chronos_edge_cnn",
        )


# Explicit architecture aliases
ChronosBiometricHybridV1 = BiometricMultiTaskModel
ConvNeXtV2BiometricModel = BiometricMultiTaskModel
UnifiedBiometricBackbone = BiometricMultiTaskModel

__all__ = [
    "MODEL_ARCHITECTURE_NAME",
    "PROVENANCE_CHRONOLOGICAL_ID",
    "PROVENANCE_APPARENT_ID",
    "PROVENANCE_AGNOSTIC_ID",
    "PROVENANCE_UNKNOWN_ID",
    "NUM_PROVENANCE_MODES",
    "soft_bound_log_variance",
    "map_provenance_label_to_id",
    "GlobalResponseNorm2d",
    "GlobalResponseNorm1d",
    "PhotometricRetinexStem",
    "EpidermalHighFreqBranch",
    "ProvenanceDualModeAdapter",
    "BlurPool2d",
    "CoordinateAttention",
    "ChronosCrossScaleAttentionBlock",
    "MultiScaleBiometricFusion",
    "ConvNeXtV2BiometricHead",
    "MobileNetV4BiometricHead",
    "FallbackStem",
    "BiometricMultiTaskModel",
    "ChronosHybridNetV1Base",
    "ChronosHybridNetV2Base",
    "ChronosEdgeCNN",
    "ChronosBiometricHybridV1",
    "ConvNeXtV2BiometricModel",
    "UnifiedBiometricBackbone",
    "save_sharded_checkpoint",
    "load_sharded_checkpoint",
    "build_model_from_checkpoint",
]
