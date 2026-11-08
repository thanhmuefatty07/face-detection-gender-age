"""
Geometric Alignment & Anthropometric Pose Estimation
=====================================================
Implements:
1. Umeyama (1991) closed-form least-squares similarity transformation to ArcFace canonical coordinates.
2. Anthropometric 3D solvePnP Head Pose Euler Angle estimation with frontal pitch normalization.
"""

from __future__ import annotations
import math
from typing import Tuple, Optional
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
    [-25.0, -30.0, -15.0],  # Left eye pupil (above nose)
    [ 25.0, -30.0, -15.0],  # Right eye pupil (above nose)
    [  0.0,   0.0,   0.0],  # Pronasale (nose tip origin)
    [-21.0,  30.0, -15.0],  # Left cheilion / mouth corner (below nose)
    [ 21.0,  30.0, -15.0]   # Right cheilion / mouth corner (below nose)
], dtype=np.float64)


def umeyama_similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    Computes optimal 2D similarity transform matrix M [2x3] such that dst ~ M * src.
    Solves min || dst - (c * R * src + t) ||_F using SVD.
    """
    assert src.shape == dst.shape and src.shape[1] == 2, "src and dst must be (N, 2)"
    n, m = src.shape

    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)

    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    var_src = np.mean(np.sum(src_demean**2, axis=1))
    if var_src < 1e-8:
        # Collinear or degenerate points, return identity affine
        M = np.eye(2, 3, dtype=np.float32)
        M[:, 2] = dst_mean - src_mean
        return M

    # Covariance matrix
    sigma = np.dot(dst_demean.T, src_demean) / n

    # SVD
    U, D, Vt = np.linalg.svd(sigma)
    S = np.eye(m)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[m - 1, m - 1] = -1

    R = np.dot(U, np.dot(S, Vt))
    c = (1.0 / var_src) * np.trace(np.dot(np.diag(D), S))
    t = dst_mean - c * np.dot(R, src_mean)

    M = np.zeros((2, 3), dtype=np.float32)
    M[:2, :2] = c * R
    M[:2, 2] = t
    return M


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
    iod = float(np.linalg.norm(image_points[1] - image_points[0]))
    emd = float(np.linalg.norm(mouth_mid - eye_mid))
    span = math.hypot(iod, emd)
    if iod < 1.0 or emd < 1.0 or span < 1.5:
        return (999.0, 999.0, 999.0)

    if int(image_width) != 160 or int(image_height) != 160:
        canonical_span = 76.890628
        canonical_mid = np.array([80.037716, 102.774017], dtype=np.float64)
        cur_mid = 0.5 * (eye_mid + mouth_mid)
        scale = canonical_span / span
        image_points = (image_points - cur_mid) * scale + canonical_mid
        focal_length = 160.0
        center = (80.0, 80.0)
    else:
        focal_length = float(image_width)
        center = (image_width / 2.0, image_height / 2.0)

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
) -> np.ndarray:
    """
    Enforces anthropometric craniofacial constraints on 5-point facial landmarks
    (left eye, right eye, nose tip, left mouth, right mouth).
    Under motion blur, low light, or raking shadows, detector landmarks often pinch
    inward horizontally and drift upward, causing Umeyama similarity alignment to
    over-zoom and clip the hair crown and jawline (which degrades gender & age accuracy).
    """
    pts = np.asarray(landmarks_5, dtype=np.float32).copy()
    if pts.shape != (5, 2) or not np.all(np.isfinite(pts)):
        return pts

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
    min_iod_ratio = 1.08 if is_degraded else 0.78
    target_iod = max(iod, min_iod_ratio * emd)
    if iod < target_iod:
        pts[0] = eye_mid - 0.5 * target_iod * eye_unit
        pts[1] = eye_mid + 0.5 * target_iod * eye_unit
        iod = target_iod

    mw = float(np.linalg.norm(pts[4] - pts[3]))
    min_mw_ratio = 0.85 if is_degraded else 0.65
    target_mw = max(mw, min_mw_ratio * iod)
    if mw < target_mw:
        pts[3] = mouth_mid - 0.5 * target_mw * eye_unit
        pts[4] = mouth_mid + 0.5 * target_mw * eye_unit

    nose_proj = float(np.dot(pts[2] - eye_mid, eye_unit))
    max_nose_offset = 0.20 * iod
    if abs(nose_proj) > max_nose_offset:
        clamped_proj = float(np.clip(nose_proj, -max_nose_offset, max_nose_offset))
        pts[2] = pts[2] + (clamped_proj - nose_proj) * eye_unit

    if is_degraded:
        c_pt = pts.mean(axis=0, keepdims=True)
        pts = (pts - c_pt) * 1.25 + c_pt + np.array([[0.0, 2.5]], dtype=np.float32)

    return pts


class UmeyamaAligner:
    """
    Canonical facial geometry normalizer using Umeyama similarity transform.
    Standardizes faces to ArcFace 224x224 (or custom size) without non-rigid shear,
    with anthropometric landmark regularization under optical turbulence.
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
    def _is_patch_degraded(image: np.ndarray, src_pts: np.ndarray) -> bool:
        if image is None or image.size == 0 or src_pts.shape != (5, 2):
            return False
        h, w = image.shape[:2]
        if min(h, w) <= 224:
            return False
        min_x = max(0, int(np.min(src_pts[:, 0]) - 24))
        max_x = min(w, int(np.max(src_pts[:, 0]) + 24))
        min_y = max(0, int(np.min(src_pts[:, 1]) - 24))
        max_y = min(h, int(np.max(src_pts[:, 1]) + 24))
        if max_x - min_x < 16 or max_y - min_y < 16:
            return False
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
        return bool(lap_smooth_norm < 16.0 or (mean_l < 45.0 and hf_noise > 2.0))

    def align(self, image: np.ndarray, landmarks: FaceLandmarks | np.ndarray) -> np.ndarray:
        """
        Warps and aligns face image to canonical reference coordinates.
        Automatically stabilizes pinched landmarks under motion blur or low light.
        """
        if isinstance(landmarks, FaceLandmarks):
            src_pts = landmarks.points
        else:
            src_pts = np.asarray(landmarks, dtype=np.float32)

        is_deg = self._is_patch_degraded(image, src_pts)
        reg_pts = regularize_landmarks_5pt(src_pts, is_degraded=is_deg)

        M = umeyama_similarity_transform(reg_pts, self.canonical_points)
        aligned = cv2.warpAffine(
            image,
            M,
            (self.target_size, self.target_size),
            flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REFLECT_101
        )
        return aligned

