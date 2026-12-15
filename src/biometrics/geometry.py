"""
Exact REF_224 Geometric Alignment, Fast Head Pose & One-Euro Landmark Filter
============================================================================
Implements:
  1. Exact unweighted Umeyama (1991) 2D similarity transform to `ARCFACE_CANONICAL_224`
     (`INTER_LANCZOS4`, `BORDER_REFLECT_101`), bit-identical to `v3-rev3` curation and
     Stage-4 verification (zero nose clamping, zero dynamic zoom-out, zero pre-Retinex mutation).
  2. Fast (<0.02 ms) geometric 5-point head pose estimation (yaw, pitch, roll).
  3. One-Euro adaptive low-pass landmark filter (Casiez et al., CHI 2012) for jitter-free
     real-time webcam tracking.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np

from .types import HeadPose

# InsightFace ArcFace 112x112 canonical 5-point reference:
# [left_eye, right_eye, nose_tip, left_mouth, right_mouth]
ARCFACE_CANONICAL_112: np.ndarray = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Exact 2.0x scale canonical reference for CHRONOS-HybridNet V2 Flagship (224x224)
ARCFACE_CANONICAL_224: np.ndarray = (ARCFACE_CANONICAL_112 * 2.0).astype(np.float32)


def _array_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Converts a non-uint8 image array into uint8 without mutating uint8 data."""
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return (arr >> 8).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.floating):
        finite_mask = np.isfinite(arr)
        if not np.any(finite_mask):
            return np.zeros(arr.shape, dtype=np.uint8)
        finite_vals = arr[finite_mask]
        min_val = float(np.min(finite_vals))
        max_val = float(np.max(finite_vals))
        if min_val >= -1e-6 and max_val <= 1.0 + 1e-6:
            cleaned = np.where(finite_mask, arr, 0.0)
            return np.rint(np.clip(cleaned, 0.0, 1.0) * 255.0).astype(np.uint8)
        cleaned = np.where(finite_mask, arr, 0.0)
        return np.clip(np.rint(cleaned), 0.0, 255.0).astype(np.uint8)
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * np.uint8(255)
    return np.clip(arr, 0, 255).astype(np.uint8)


def normalize_bgr_uint8(image: np.ndarray) -> np.ndarray:
    """
    Normalizes genuine non-uint8 / non-3ch images into an HxWx3 `uint8` BGR array:
      - Standard HxWx3 `uint8` BGR passes through BIT-IDENTICALLY untouched (zero copy,
        zero pre-Retinex photometric mutation).
      - `uint16` -> `>> 8` (top 8 bits)
      - `float` in `[0, 1]` -> `* 255`; `float` with values `> 1` -> clipped `[0, 255]`
      - 2D grayscale `(H, W)` or `(H, W, 1)` -> 3-channel BGR via `COLOR_GRAY2BGR`
      - 4-channel BGRA `(H, W, 4)` -> 3-channel BGR slice `[:, :, :3]`
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8:
        return image
    if image.ndim == 2:
        u8 = _array_to_uint8(image)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3:
        channels = int(image.shape[2])
        if channels == 1:
            u8 = _array_to_uint8(image[:, :, 0])
            return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
        if channels == 3:
            return _array_to_uint8(image)
        if channels == 4:
            return np.ascontiguousarray(_array_to_uint8(image[:, :, :3]))
        raise ValueError(f"Unsupported image channel count: {image.shape}")
    raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}")


_normalize_bgr_uint8 = normalize_bgr_uint8


def umeyama_similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    Computes the closed-form unweighted 2D similarity transform matrix `M` (2, 3) float32
    minimizing `sum_i || dst_i - (c * R * src_i + t) ||_2^2` via Umeyama (1991) SVD.
    """
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    if src_f.shape != dst_f.shape or src_f.ndim != 2 or src_f.shape[1] != 2 or src_f.shape[0] < 2:
        raise ValueError(f"src and dst must share shape (N>=2, 2); got {src_f.shape} vs {dst_f.shape}")
    if not (np.all(np.isfinite(src_f)) and np.all(np.isfinite(dst_f))):
        raise ValueError("src and dst coordinates must be finite.")

    n, dim = src_f.shape
    src_mean = src_f.mean(axis=0)
    dst_mean = dst_f.mean(axis=0)
    src_demean = src_f - src_mean
    dst_demean = dst_f - dst_mean

    var_src = float(np.sum(src_demean * src_demean) / n)
    if var_src < 1e-8:
        mat = np.eye(2, 3, dtype=np.float32)
        mat[:, 2] = (dst_mean - src_mean).astype(np.float32)
        return mat

    cov = (dst_demean.T @ src_demean) / float(n)
    u_mat, singular_vals, vt_mat = np.linalg.svd(cov)
    sign_mat = np.eye(dim, dtype=np.float64)
    if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0.0:
        sign_mat[dim - 1, dim - 1] = -1.0

    rot = u_mat @ sign_mat @ vt_mat
    scale = (1.0 / var_src) * float(np.sum(singular_vals * np.diag(sign_mat)))
    trans = dst_mean - scale * (rot @ src_mean)

    mat = np.zeros((2, 3), dtype=np.float32)
    mat[:2, :2] = (scale * rot).astype(np.float32)
    mat[:2, 2] = trans.astype(np.float32)
    return mat


def align_face_224(
    image_bgr: np.ndarray,
    landmarks_5pt: np.ndarray,
    target_size: int = 224,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Warps `image_bgr` to exact `ARCFACE_CANONICAL_224` (or proportionally scaled `target_size`)
    using unweighted Umeyama similarity transform + `cv2.INTER_LANCZOS4` + `cv2.BORDER_REFLECT_101`.

    Returns:
        (aligned_crop_bgr, transform_matrix_2x3)
    """
    bgr = normalize_bgr_uint8(image_bgr)

    dst_pts = (
        ARCFACE_CANONICAL_224
        if target_size == 224
        else (ARCFACE_CANONICAL_112 * (float(target_size) / 112.0)).astype(np.float32)
    )
    src_pts = np.asarray(landmarks_5pt, dtype=np.float32)
    mat = umeyama_similarity_transform(src_pts, dst_pts)
    aligned = cv2.warpAffine(
        bgr,
        mat,
        (int(target_size), int(target_size)),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return aligned, mat


def estimate_head_pose(landmarks_5pt: np.ndarray) -> HeadPose:
    """
    Fast (<0.02 ms) geometric head pose heuristic (yaw, pitch, roll in degrees)
    from 5-point landmarks [left_eye, right_eye, nose_tip, left_mouth, right_mouth].
    """
    pts = np.asarray(landmarks_5pt, dtype=np.float64)
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        return HeadPose(yaw=0.0, pitch=0.0, roll=0.0)

    eye_mid = 0.5 * (pts[0] + pts[1])
    mouth_mid = 0.5 * (pts[3] + pts[4])
    eye_vec = pts[1] - pts[0]
    em_vec = mouth_mid - eye_mid

    iod = float(np.linalg.norm(eye_vec))
    emd = float(np.linalg.norm(em_vec))
    if iod < 2.0 or emd < 2.0:
        return HeadPose(yaw=0.0, pitch=0.0, roll=0.0)

    ux = eye_vec / iod
    uy = em_vec / emd
    nose_offset_x = float(np.dot(pts[2] - 0.5 * (eye_mid + mouth_mid), ux)) / iod
    nose_ratio_y = float(np.dot(pts[2] - eye_mid, uy)) / emd

    yaw = float(np.clip(nose_offset_x * 95.0, -75.0, 75.0))
    pitch = float(np.clip((nose_ratio_y - 0.52) * 110.0, -60.0, 60.0))
    roll = float(np.clip(math.degrees(math.atan2(float(eye_vec[1]), float(eye_vec[0]))), -90.0, 90.0))
    return HeadPose(yaw=yaw, pitch=pitch, roll=roll)


class OneEuroLandmarkFilter:
    """
    Velocity-adaptive One-Euro low-pass filter (Casiez et al., CHI 2012) for 5-point landmarks.
    Eliminates stationary detector quantization jitter while reacting cleanly to fast head motion.
    """

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.035,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, pts: np.ndarray, timestamp: float) -> np.ndarray:
        cur = np.asarray(pts, dtype=np.float32)
        if not np.all(np.isfinite(cur)):
            return cur
        ts = float(timestamp)
        ts_finite = math.isfinite(ts)
        if self._x_prev is None or cur.shape != self._x_prev.shape:
            self._x_prev = cur.copy()
            self._dx_prev = np.zeros_like(cur, dtype=np.float32)
            self._t_prev = ts if ts_finite else None
            return self._x_prev.copy()

        if ts_finite and self._t_prev is not None:
            dt = max(1e-3, min(0.5, ts - float(self._t_prev)))
            self._t_prev = ts
        else:
            dt = 1.0 / 30.0
            if ts_finite:
                self._t_prev = ts

        scale_ref = 1.0
        if cur.shape == (5, 2):
            iod = float(np.linalg.norm(cur[1] - cur[0]))
            scale_ref = max(12.0, iod)

        a_d = float(self._alpha(self.d_cutoff, dt))
        dx = (cur - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        delta_px = (
            float(np.max(np.linalg.norm(cur - self._x_prev, axis=-1)))
            if cur.ndim == 2
            else float(np.max(np.abs(cur - self._x_prev)))
        )
        if delta_px > 0.65 * scale_ref:
            self._x_prev = cur.copy()
            self._dx_prev = np.zeros_like(cur, dtype=np.float32)
            return self._x_prev.copy()

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = self._alpha(cutoff, dt)
        x_hat = alpha * cur + (1.0 - alpha) * self._x_prev
        self._x_prev = x_hat.astype(np.float32)
        return self._x_prev.copy()
