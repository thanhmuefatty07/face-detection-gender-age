"""
Geometric Alignment & Anthropometric Pose Estimation
=====================================================
Implements:
1. Umeyama (1991) closed-form unweighted & confidence-weighted similarity transform to ArcFace canonical coordinates.
2. One-Euro (Casiez et al., CHI 2012) adaptive low-pass landmark stabilizer removing high-frequency pixel jitter without motion lag.
3. Fast geometric & 3D solvePnP Head Pose Euler Angle estimation with frontal pitch normalization.
"""

from __future__ import annotations
import math
from typing import Optional, Tuple
import cv2
import numpy as np

from .types import FaceLandmarks


# ArcFace 112x112 canonical reference points (InsightFace standard)
ARCFACE_CANONICAL_112 = np.array([
    [38.2946, 51.6963],   # Left eye
    [73.5318, 51.5014],   # Right eye
    [56.0252, 71.7366],   # Nose tip
    [41.5493, 92.3655],   # Left mouth corner
    [70.7299, 92.2041]    # Right mouth corner
], dtype=np.float32)

# ArcFace 160x160 scaled reference points
ARCFACE_CANONICAL_160 = ARCFACE_CANONICAL_112 * (160.0 / 112.0)

# ArcFace 224x224 native ConvNeXt-V2 canonical reference points (exact 2.0x scale of 112x112)
ARCFACE_CANONICAL_224 = ARCFACE_CANONICAL_112 * 2.0

# Anthropometric 3D Head Model (in mm) - canonical coordinates
ANTHROPOMETRIC_HEAD_3D = np.array([
    [-38.0, -32.0, -15.0],  # Left eye pupil (above nose)
    [ 38.0, -32.0, -15.0],  # Right eye pupil (above nose)
    [  0.0,   0.0,   0.0],  # Pronasale (nose tip origin)
    [-32.0,  32.0, -15.0],  # Left cheilion / mouth corner (below nose)
    [ 32.0,  32.0, -15.0]   # Right cheilion / mouth corner (below nose)
], dtype=np.float64)


def umeyama_similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    Computes optimal 2D similarity transform matrix M [2x3] such that dst ~ M * src.
    Solves min || dst - (c * R * src + t) ||_F using SVD.
    """
    return umeyama_weighted_similarity_transform(src, dst, weights=None)


def umeyama_weighted_similarity_transform(
    src: np.ndarray,
    dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Computes weighted 2D similarity transform M [2x3] minimizing:
        sum_i w_i || dst_i - (c * R * src_i + t) ||_2^2
    When weights is None, reduces identically to standard Umeyama (1991).
    """
    assert src.shape == dst.shape and src.shape[1] == 2, "src and dst must be (N, 2)"
    n, m = src.shape

    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)

    if weights is None:
        w = np.full(n, 1.0 / max(1, n), dtype=np.float64)
    else:
        w_raw = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w_raw.shape[0] != n or not np.all(np.isfinite(w_raw)):
            w = np.full(n, 1.0 / max(1, n), dtype=np.float64)
        else:
            w_raw = np.clip(w_raw, 1e-3, None)
            w = w_raw / float(np.sum(w_raw))

    src_mean = np.sum(w[:, None] * src_f, axis=0)
    dst_mean = np.sum(w[:, None] * dst_f, axis=0)

    src_demean = src_f - src_mean
    dst_demean = dst_f - dst_mean

    var_src = float(np.sum(w * np.sum(src_demean ** 2, axis=1)))
    if var_src < 1e-8:
        M = np.eye(2, 3, dtype=np.float32)
        M[:, 2] = (dst_mean - src_mean).astype(np.float32)
        return M

    sigma = (dst_demean * w[:, None]).T @ src_demean
    U, D, Vt = np.linalg.svd(sigma)
    S = np.eye(m, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[m - 1, m - 1] = -1.0

    R = U @ S @ Vt
    c = (1.0 / var_src) * float(np.trace(np.diag(D) @ S))
    t = dst_mean - c * (R @ src_mean)

    M = np.zeros((2, 3), dtype=np.float32)
    M[:2, :2] = (c * R).astype(np.float32)
    M[:2, 2] = t.astype(np.float32)
    return M


def estimate_head_pose_from_landmarks(pts_5x2: np.ndarray) -> Tuple[float, float]:
    """
    Fast geometric (<0.02ms) head yaw & pitch estimate (degrees) directly from 5-point landmarks
    [left_eye, right_eye, nose, left_mouth, right_mouth], used for weighted alignment & TargetLocker pose penalty.
    """
    pts = np.asarray(pts_5x2, dtype=np.float64)
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        return 0.0, 0.0

    eye_mid = 0.5 * (pts[0] + pts[1])
    mouth_mid = 0.5 * (pts[3] + pts[4])
    eye_vec = pts[1] - pts[0]
    em_vec = mouth_mid - eye_mid
    iod = float(np.linalg.norm(eye_vec))
    emd = float(np.linalg.norm(em_vec))
    if iod < 2.0 or emd < 2.0:
        return 0.0, 0.0

    ux = eye_vec / iod
    uy = em_vec / emd
    nose_offset_x = float(np.dot(pts[2] - 0.5 * (eye_mid + mouth_mid), ux)) / iod
    nose_ratio_y = float(np.dot(pts[2] - eye_mid, uy)) / emd

    # Map normalized eye-nose asymmetry into approximate yaw/pitch degrees
    yaw_deg = float(np.clip(nose_offset_x * 95.0, -75.0, 75.0))
    pitch_deg = float(np.clip((nose_ratio_y - 0.52) * 110.0, -60.0, 60.0))
    return yaw_deg, pitch_deg


class OneEuroLandmarkFilter:
    """
    Velocity-adaptive 1-Euro low-pass filter (Casiez et al., CHI 2012) for 5-point facial landmarks.
    Eliminates stationary detector quantization jitter (low min_cutoff) while reacting
    immediately without trailing lag during fast head rotation (speed-proportional beta).
    """

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.035,
        d_cutoff: float = 1.0,
    ):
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
        if self._x_prev is None or self._t_prev is None or cur.shape != self._x_prev.shape:
            self._x_prev = cur.copy()
            self._dx_prev = np.zeros_like(cur, dtype=np.float32)
            self._t_prev = float(timestamp)
            return self._x_prev.copy()

        dt = max(1e-3, min(0.5, float(timestamp) - float(self._t_prev)))
        self._t_prev = float(timestamp)

        # Normalize motion speed by inter-ocular distance when 5-pt landmarks are given
        scale_ref = 1.0
        if cur.shape == (5, 2):
            iod = float(np.linalg.norm(cur[1] - cur[0]))
            scale_ref = max(12.0, iod)

        a_d = float(self._alpha(self.d_cutoff, dt))
        dx = (cur - self._x_prev) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        # Large-jump teleport reset (> 0.65 IOD per frame likely indicates new scene cut / detector re-snap)
        delta_px = float(np.max(np.linalg.norm(cur - self._x_prev, axis=-1))) if cur.ndim == 2 else float(np.max(np.abs(cur - self._x_prev)))
        if delta_px > 0.65 * scale_ref and dt >= 0.02:
            self._x_prev = cur.copy()
            self._dx_prev = np.zeros_like(cur, dtype=np.float32)
            return self._x_prev.copy()

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * cur + (1.0 - a) * self._x_prev
        self._x_prev = x_hat.astype(np.float32)
        return self._x_prev.copy()


def normalize_angle_to_frontal(angle: float) -> float:
    """
    Normalizes Euler angles to [-90.0, 90.0] for frontal cameras.
    Resolves the 180° solvePnP inversion artifact when the face normal faces the camera.
    """
    while angle > 90.0:
        angle -= 180.0
    while angle < -90.0:
        angle += 180.0
    return angle


def estimate_head_pose_pnp(
    landmarks_5: np.ndarray,
    image_width: int,
    image_height: int
) -> Tuple[float, float, float]:
    """
    Estimates 3D Head Pose Euler angles (Yaw, Pitch, Roll in degrees) using solvePnP.
    Uses canonical 160x160 isotropic frame normalization for off-center/non-160 portraits
    and frontal angle normalization to prevent off-center translation bias and 180° inversion.
    """
    if landmarks_5 is None or landmarks_5.shape != (5, 2):
        return (0.0, 0.0, 0.0)

    image_points = landmarks_5.astype(np.float64)
    eye_mid = 0.5 * (image_points[0] + image_points[1])
    mouth_mid = 0.5 * (image_points[3] + image_points[4])
    eye_vec = image_points[1] - image_points[0]
    em_vec = mouth_mid - eye_mid
    iod = float(np.linalg.norm(eye_vec))
    emd = float(np.linalg.norm(em_vec))
    span = math.hypot(iod, emd)
    if iod < 1.0 or emd < 1.0 or span < 1.5:
        return (999.0, 999.0, 999.0)

    ux = eye_vec / iod
    uy = np.array([-ux[1], ux[0]], dtype=np.float64)
    if float(np.dot(em_vec, uy)) < 0.0:
        uy = -uy

    roll_rad = math.atan2(eye_vec[1], eye_vec[0])
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    rot_2d = np.array([[cr, -sr], [sr, cr]], dtype=np.float64)

    nx = float(np.dot(image_points[2] - 0.5 * (eye_mid + mouth_mid), ux)) / iod
    ny_raw = float(np.dot(image_points[2] - eye_mid, em_vec)) / (emd * emd)
    # Calibrate neutral anatomical pronasale ratio [0.495, 0.565] to prevent -16.8 deg pitch bias
    if 0.495 <= ny_raw <= 0.565:
        ny = 0.50 + 0.15 * (ny_raw - 0.530)
    elif ny_raw > 0.565:
        ny = 0.50 + 0.15 * 0.035 + 0.85 * (ny_raw - 0.565)
    else:
        ny = 0.50 - 0.15 * 0.035 + 0.85 * (ny_raw - 0.495)

    canon_pts_local = np.array([
        [-38.0, -32.0],
        [ 38.0, -32.0],
        [ nx * 76.0, -32.0 + ny * 64.0],
        [-32.0,  32.0],
        [ 32.0,  32.0],
    ], dtype=np.float64)
    image_points = (canon_pts_local @ rot_2d.T) + np.array([80.0, 80.0], dtype=np.float64)
    focal_length = 160.0
    center = (80.0, 80.0)

    camera_matrix = np.array([
        [focal_length, 0.0, center[0]],
        [0.0, focal_length, center[1]],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    try:
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.array([[0.0], [0.0], [float(focal_length)]], dtype=np.float64)
        success, rot_vec, trans_vec = cv2.solvePnP(
            ANTHROPOMETRIC_HEAD_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            rvec=rvec,
            tvec=tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            return (999.0, 999.0, 999.0)

        rot_mat, _ = cv2.Rodrigues(rot_vec)

        # Extract Tait-Bryan Euler angles (ZYX convention)
        sy = math.sqrt(rot_mat[0, 0]**2 + rot_mat[1, 0]**2)
        singular = sy < 1e-6

        if not singular:
            pitch = math.degrees(math.atan2(rot_mat[2, 1], rot_mat[2, 2]))
            yaw = math.degrees(math.atan2(-rot_mat[2, 0], sy))
            roll = math.degrees(math.atan2(rot_mat[1, 0], rot_mat[0, 0]))
        else:
            pitch = math.degrees(math.atan2(-rot_mat[1, 2], rot_mat[1, 1]))
            yaw = math.degrees(math.atan2(-rot_mat[2, 0], sy))
            roll = 0.0

        pitch = normalize_angle_to_frontal(pitch)
        yaw = normalize_angle_to_frontal(yaw)
        roll = normalize_angle_to_frontal(roll)

        return (round(yaw, 2), round(pitch, 2), round(roll, 2))
    except Exception:
        return (0.0, 0.0, 0.0)


def regularize_landmarks_5pt(
    landmarks_5: np.ndarray,
    is_degraded: bool = False,
    degradation_alpha: Optional[float] = None,
) -> np.ndarray:
    """
    Enforces anthropometric craniofacial constraints on 5-point facial landmarks
    (left eye, right eye, nose tip, left mouth, right mouth).
    Under severe motion blur or low-light turbulence (`degradation_alpha in [0, 1]`),
    smoothly widens landmark regularization and context scale continuously in [1.00, 1.25]
    (zero binary step discontinuity) so blurred hair crowns and jawlines are not clipped.
    """
    pts = np.asarray(landmarks_5, dtype=np.float32).copy()
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        return pts

    alpha = (
        float(np.clip(degradation_alpha, 0.0, 1.0))
        if degradation_alpha is not None
        else (1.0 if is_degraded else 0.0)
    )

    if pts[0, 0] > pts[1, 0]:
        pts[[0, 1]] = pts[[1, 0]]
    if pts[3, 0] > pts[4, 0]:
        pts[[3, 4]] = pts[[4, 3]]

    eye_mid = 0.5 * (pts[0] + pts[1])
    mouth_mid = 0.5 * (pts[3] + pts[4])
    iod = float(np.linalg.norm(pts[1] - pts[0]))
    emd = float(np.linalg.norm(mouth_mid - eye_mid))
    if iod < 2.0 or emd < 2.0:
        return pts

    eye_unit = (pts[1] - pts[0]) / max(iod, 1e-5)
    min_iod_ratio = 0.78 + 0.30 * alpha
    target_iod = max(iod, min_iod_ratio * emd)
    if iod < target_iod:
        pts[0] = eye_mid - 0.5 * target_iod * eye_unit
        pts[1] = eye_mid + 0.5 * target_iod * eye_unit
        iod = target_iod

    mw = float(np.linalg.norm(pts[4] - pts[3]))
    min_mw_ratio = 0.65 + 0.20 * alpha
    target_mw = max(mw, min_mw_ratio * iod)
    if mw < target_mw:
        pts[3] = mouth_mid - 0.5 * target_mw * eye_unit
        pts[4] = mouth_mid + 0.5 * target_mw * eye_unit

    nose_proj = float(np.dot(pts[2] - eye_mid, eye_unit))
    max_nose_offset = 0.20 * iod
    if abs(nose_proj) > max_nose_offset:
        clamped_proj = float(np.clip(nose_proj, -max_nose_offset, max_nose_offset))
        pts[2] = pts[2] + (clamped_proj - nose_proj) * eye_unit

    if alpha > 1e-4:
        # Smooth C1 continuous scale ramp [1.00 .. 1.25] replacing any binary step jump
        scale = 1.0 + 0.25 * alpha
        c_pt = pts.mean(axis=0, keepdims=True)
        pts = (pts - c_pt) * scale + c_pt + np.array([[0.0, 2.5 * alpha]], dtype=np.float32)

    return pts


class UmeyamaAligner:
    """
    Canonical facial geometry normalizer using unweighted or pose-weighted Umeyama similarity transform.
    Standardizes faces to ArcFace 224x224 (or custom size) without non-rigid shear or discrete zoom steps.
    """

    regularize_landmarks_5pt = staticmethod(regularize_landmarks_5pt)

    def __init__(self, target_size: int = 224):
        self.target_size = target_size
        if target_size == 224:
            self.canonical_points = ARCFACE_CANONICAL_224
        elif target_size == 160:
            self.canonical_points = ARCFACE_CANONICAL_160
        elif target_size == 112:
            self.canonical_points = ARCFACE_CANONICAL_112
        else:
            self.canonical_points = ARCFACE_CANONICAL_112 * (target_size / 112.0)

    @staticmethod
    def _compute_degradation_alpha(image: np.ndarray, src_pts: np.ndarray) -> float:
        """
        Computes a smooth C1 Hermite ramp in [0.0, 1.0] measuring optical blur / dark-noise
        turbulence on the face patch (0.0 on all clean/normal frames, ramping smoothly to 1.0
        under severe motion blur or dark+noisy turbulence without any binary step jump).
        """
        if image is None or image.size == 0 or src_pts.shape != (5, 2):
            return 0.0
        h, w = image.shape[:2]
        if min(h, w) <= 224:
            return 0.0
        min_x = max(0, int(np.min(src_pts[:, 0]) - 24))
        max_x = min(w, int(np.max(src_pts[:, 0]) + 24))
        min_y = max(0, int(np.min(src_pts[:, 1]) - 24))
        max_y = min(h, int(np.max(src_pts[:, 1]) + 24))
        if max_x - min_x < 16 or max_y - min_y < 16:
            return 0.0
        roi = image[min_y:max_y, min_x:max_x]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 and roi.shape[2] >= 3 else roi
        if gray.ndim == 3:
            gray = gray[:, :, 0]
        gray_norm = cv2.resize(gray, (160, 160), interpolation=cv2.INTER_LINEAR)
        mean_l = float(np.mean(gray_norm))
        g_smooth = cv2.GaussianBlur(gray_norm, (5, 5), 1.3)
        hf_noise = float(np.std(gray_norm.astype(np.float32) - g_smooth.astype(np.float32)))
        illum_scale = min(4.2, 120.0 / max(mean_l, 10.0)) if mean_l < 95.0 else 1.0
        lap_smooth_norm = float(cv2.Laplacian(g_smooth.astype(np.float32) * illum_scale, cv2.CV_32F).var())

        # Smooth Hermite ramp for blur: 0.0 at lap >= 22.0, 1.0 at lap <= 12.0
        t_blur = float(np.clip((22.0 - lap_smooth_norm) / 10.0, 0.0, 1.0))
        s_blur = t_blur * t_blur * (3.0 - 2.0 * t_blur)

        # Smooth Hermite ramp for dark sensor noise
        t_dark = float(np.clip((52.0 - mean_l) / 14.0, 0.0, 1.0)) * float(np.clip((hf_noise - 1.5) / 1.5, 0.0, 1.0))
        s_dark = t_dark * t_dark * (3.0 - 2.0 * t_dark)
        return float(max(s_blur, s_dark))

    @staticmethod
    def _is_patch_degraded(image: np.ndarray, src_pts: np.ndarray) -> bool:
        """API-compatible boolean view of the continuous degradation ramp."""
        return UmeyamaAligner._compute_degradation_alpha(image, src_pts) >= 0.5

    @staticmethod
    def _compute_pose_landmark_weights(pts: np.ndarray) -> Optional[np.ndarray]:
        """Softly downweights foreshortened far-side eye/mouth corners only under strong yaw (>28 deg)."""
        yaw_deg, _ = estimate_head_pose_from_landmarks(pts)
        abs_yaw = abs(yaw_deg)
        if abs_yaw < 28.0:
            return None
        att = max(0.45, 1.0 - 0.012 * (abs_yaw - 28.0))
        if yaw_deg > 0.0:
            # Turned right -> left face side foreshortened
            return np.array([att, 1.0, 1.0, att, 1.0], dtype=np.float64)
        return np.array([1.0, att, 1.0, 1.0, att], dtype=np.float64)

    def align(
        self,
        image: np.ndarray,
        landmarks: FaceLandmarks | np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Warps and aligns face image to canonical reference coordinates smoothly.
        """
        aligned, _ = self.align_with_landmarks(image, landmarks, weights=weights)
        return aligned

    def align_with_landmarks(
        self,
        image: np.ndarray,
        landmarks: FaceLandmarks | np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Warps and aligns face image to canonical reference coordinates and returns
        both the warped crop and the 5 landmarks transformed into the aligned coordinate space.
        """
        if isinstance(landmarks, FaceLandmarks):
            src_pts = landmarks.points
        else:
            src_pts = np.asarray(landmarks, dtype=np.float32)

        deg_alpha = self._compute_degradation_alpha(image, src_pts)
        reg_pts = regularize_landmarks_5pt(src_pts, degradation_alpha=deg_alpha)
        eff_weights = weights if weights is not None else self._compute_pose_landmark_weights(reg_pts)

        M = umeyama_weighted_similarity_transform(reg_pts, self.canonical_points, weights=eff_weights)
        aligned = cv2.warpAffine(
            image,
            M,
            (self.target_size, self.target_size),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT_101
        )
        lms_aligned = np.clip((reg_pts @ M[:, :2].T) + M[:, 2], 0.0, float(self.target_size))
        return aligned, np.round(lms_aligned.astype(np.float32), 2)


