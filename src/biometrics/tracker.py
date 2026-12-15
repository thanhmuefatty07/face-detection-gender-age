"""
Multi-Face ByteTracker (128-D Re-ID) & Range-Only Temporal TargetLocker
=======================================================================
100% pure-NumPy (zero SciPy / zero PyTorch dependency):
  1. Exact Hungarian linear sum assignment (`linear_sum_assignment_np`).
  2. Two-tier ByteTrack with Joseph-stabilized constant-velocity Kalman box filter
     and 128-D Re-ID cosine appearance matching & occlusion recovery.
  3. `TargetLocker` temporal EMA smoothing for rock-solid **range-only** age display
     (default `Tight <=5y` `[P25, P75]` IQR, e.g. `25-30y | Female 99%`, plus `23-Bracket`
     and `Conformal-90`) with boundary deadband hysteresis and calibration-preserving
     unit-gain EMA gender log-odds smoothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from .conformal import (
    FINE_AGE_INTERVALS,
    ConformalAgeCalibrator,
    ConformalInterval,
    _enforce_max_width,
    _enforce_min_width,
    _round_half_up_int,
    _validate_non_negative_int,
    compute_tight_age_interval,
    decode_age_bracket_23,
)
from .types import VALID_AGE_DISPLAY_MODES, BiometricEstimate, HeadPose

# Default verified Flagship V2 (p4) 1D pred_age-band Conformal-90 quantiles
# used as fallback only when TargetLocker is instantiated standalone without a calibrator.
_DEFAULT_BAND_Q90: Dict[str, float] = {
    "0-5": 4.3550,
    "6-17": 3.8967,
    "18-39": 2.3205,
    "40-64": 3.1245,
    "65-74": 4.5762,
    "75+": 4.1715,
}
_DEFAULT_GLOBAL_Q90: float = 3.1712


def linear_sum_assignment_np(cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact pure-NumPy Hungarian / Jonker-Volgenant shortest-augmenting-path solver
    for minimum-cost rectangular linear assignment (matches `scipy.optimize.linear_sum_assignment`).
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError(f"cost_matrix must be 2D, got shape {cost.shape}")
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost_matrix must contain only finite numeric values.")

    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = n_cols, n_rows
        transposed = True

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_to_col[p[j] - 1] = j - 1

    rows = np.arange(n_rows, dtype=np.int64)
    cols = row_to_col
    if transposed:
        order = np.argsort(cols)
        return cols[order], rows[order]
    return rows, cols


class TrackState(IntEnum):
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


@dataclass
class TrackDetection:
    """Detection input passed to `ByteTracker.update()`."""

    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    score: float
    reid_feat: Optional[np.ndarray] = None  # (128,) normalized float32
    landmarks: Optional[np.ndarray] = None  # (5, 2) float32
    det_index: int = -1


class KalmanBoxTracker:
    """Joseph-stabilized constant-velocity bounding box Kalman filter."""

    def __init__(self, bbox: Tuple[float, float, float, float]) -> None:
        self.x = np.array([bbox[0], bbox[1], bbox[2], bbox[3], 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.P = np.eye(8, dtype=np.float32) * 2.0
        self.F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8), dtype=np.float32)
        self.H[:4, :4] = np.eye(4, dtype=np.float32)
        self.Q = np.eye(8, dtype=np.float32) * 0.5
        self.Q[4:, 4:] = np.eye(4, dtype=np.float32) * 0.05
        self.R = np.eye(4, dtype=np.float32) * 3.0

    def predict(self) -> Tuple[float, float, float, float]:
        self.x[4:] *= 0.70
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.current_bbox

    def update(self, bbox: Tuple[float, float, float, float]) -> None:
        z = np.asarray(bbox, dtype=np.float32)
        y = z - self.H @ self.x
        max_innov = float(np.max(np.abs(y)))
        if max_innov < 4.0:
            t_norm = float(np.clip((max_innov - 0.5) / 3.5, 0.0, 1.0))
            smooth_s = t_norm * t_norm * (3.0 - 2.0 * t_norm)
            damping = 0.15 + 0.85 * smooth_s
            y = y * damping
            self.x[4:] *= damping

        s_mat = self.H @ self.P @ self.H.T + self.R
        try:
            k_gain = self.P @ self.H.T @ np.linalg.pinv(s_mat)
        except Exception:
            k_gain = np.zeros((8, 4), dtype=np.float32)
        self.x = self.x + k_gain @ y
        i_kh = np.eye(8, dtype=np.float32) - k_gain @ self.H
        self.P = i_kh @ self.P @ i_kh.T + k_gain @ self.R @ k_gain.T
        self.P = 0.5 * (self.P + self.P.T)

    @property
    def current_bbox(self) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        return (x1, y1, x2, y2)


class STrack:
    """Single tracked face state with EMA box smoothing and 128-D Re-ID gallery vector."""

    def __init__(
        self,
        track_id: int,
        bbox: Tuple[float, float, float, float],
        score: float,
        reid_feat: Optional[np.ndarray] = None,
        det_index: int = -1,
    ) -> None:
        self.track_id = int(track_id)
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        self._ema_cx = 0.5 * (x1 + x2)
        self._ema_cy = 0.5 * (y1 + y2)
        self._ema_w = max(1.0, x2 - x1)
        self._ema_h = max(1.0, y2 - y1)
        self.bbox: Tuple[float, float, float, float] = (x1, y1, x2, y2)
        self.score = float(score)
        self.reid_feat: Optional[np.ndarray] = self._normalize_feat(reid_feat)
        self.kalman = KalmanBoxTracker(self.bbox)
        self.state = TrackState.TRACKED
        self.hits = 1
        self.time_since_update = 0
        self.last_detection: Optional[TrackDetection] = None
        self.last_det_index: int = int(det_index)

    @staticmethod
    def _normalize_feat(feat: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if feat is None:
            return None
        vec = np.asarray(feat, dtype=np.float32).ravel()
        if vec.size == 0 or not np.all(np.isfinite(vec)):
            return None
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 1e-8 else None

    def predict(self) -> None:
        self.bbox = self.kalman.predict()
        self.time_since_update += 1
        self.last_detection = None
        self.last_det_index = -1

    def update(self, det: TrackDetection) -> None:
        was_lost = (self.state == TrackState.LOST) or (self.time_since_update > 1)
        if was_lost:
            x1, y1, x2, y2 = float(det.bbox[0]), float(det.bbox[1]), float(det.bbox[2]), float(det.bbox[3])
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            reanchored = (x1, y1, x2, y2)
            self.kalman = KalmanBoxTracker(reanchored)
            self._ema_cx = 0.5 * (x1 + x2)
            self._ema_cy = 0.5 * (y1 + y2)
            self._ema_w = max(1.0, x2 - x1)
            self._ema_h = max(1.0, y2 - y1)
            self.bbox = reanchored
        else:
            self.kalman.update(det.bbox)
            kf_x1, kf_y1, kf_x2, kf_y2 = self.kalman.current_bbox
            meas_cx = 0.5 * (kf_x1 + kf_x2)
            meas_cy = 0.5 * (kf_y1 + kf_y2)
            meas_w = max(1.0, kf_x2 - kf_x1)
            meas_h = max(1.0, kf_y2 - kf_y1)

            self._ema_cx = 0.65 * meas_cx + 0.35 * self._ema_cx
            self._ema_cy = 0.65 * meas_cy + 0.35 * self._ema_cy
            self._ema_w = 0.45 * meas_w + 0.55 * self._ema_w
            self._ema_h = 0.45 * meas_h + 0.55 * self._ema_h

            self.bbox = (
                float(self._ema_cx - 0.5 * self._ema_w),
                float(self._ema_cy - 0.5 * self._ema_h),
                float(self._ema_cx + 0.5 * self._ema_w),
                float(self._ema_cy + 0.5 * self._ema_h),
            )
        self.score = float(det.score)
        self.state = TrackState.TRACKED
        self.hits += 1
        self.time_since_update = 0
        self.last_detection = det
        self.last_det_index = int(det.det_index)

        norm_new = self._normalize_feat(det.reid_feat)
        if norm_new is not None:
            if self.reid_feat is None or self.reid_feat.shape != norm_new.shape:
                self.reid_feat = norm_new
            else:
                blended = 0.88 * self.reid_feat + 0.12 * norm_new
                b_norm = float(np.linalg.norm(blended))
                self.reid_feat = (blended / b_norm).astype(np.float32) if b_norm > 1e-8 else norm_new

    def mark_lost(self) -> None:
        self.state = TrackState.LOST
        self.last_detection = None
        self.last_det_index = -1

    def mark_removed(self) -> None:
        self.state = TrackState.REMOVED


def compute_iou_distance_matrix(
    boxes_a: List[Tuple[float, float, float, float]],
    boxes_b: List[Tuple[float, float, float, float]],
) -> np.ndarray:
    """Vectorized pairwise `1 - IoU` distance matrix."""
    n, m = len(boxes_a), len(boxes_b)
    if n == 0 or m == 0:
        return np.empty((n, m), dtype=np.float32)
    a = np.asarray(boxes_a, dtype=np.float32).reshape(n, 4)
    b = np.asarray(boxes_b, dtype=np.float32).reshape(m, 4)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.where(union > 0.0, inter / (union + 1e-8), 0.0)
    return (1.0 - iou).astype(np.float32)


def compute_cosine_distance_matrix(
    feats_a: List[Optional[np.ndarray]],
    feats_b: List[Optional[np.ndarray]],
) -> np.ndarray:
    """Vectorized pairwise cosine distance `1 - cos(a, b)` for 128-D (or arbitrary D) Re-ID vectors."""
    n, m = len(feats_a), len(feats_b)
    if n == 0 or m == 0:
        return np.empty((n, m), dtype=np.float32)

    mat = np.ones((n, m), dtype=np.float32)
    valid_a_idx: List[int] = []
    valid_a_vecs: List[np.ndarray] = []
    dim: Optional[int] = None

    for i, fa in enumerate(feats_a):
        if fa is None:
            continue
        vec = np.asarray(fa, dtype=np.float32).ravel()
        if vec.size == 0 or not np.all(np.isfinite(vec)):
            continue
        if dim is None:
            dim = vec.size
        if vec.size == dim:
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                valid_a_idx.append(i)
                valid_a_vecs.append(vec / norm)

    if not valid_a_idx or dim is None:
        return mat

    valid_b_idx: List[int] = []
    valid_b_vecs: List[np.ndarray] = []
    for j, fb in enumerate(feats_b):
        if fb is None:
            continue
        vec = np.asarray(fb, dtype=np.float32).ravel()
        if vec.size == dim and np.all(np.isfinite(vec)):
            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                valid_b_idx.append(j)
                valid_b_vecs.append(vec / norm)

    if not valid_b_idx:
        return mat

    a_mat = np.stack(valid_a_vecs, axis=0)
    b_mat = np.stack(valid_b_vecs, axis=0)
    dist = np.clip(1.0 - (a_mat @ b_mat.T), 0.0, 2.0).astype(np.float32)
    mat[np.ix_(valid_a_idx, valid_b_idx)] = dist
    return mat


class ByteTracker:
    """Two-tier ByteTrack multi-face tracker with 128-D Re-ID cosine matching."""

    def __init__(
        self,
        track_thresh: float = 0.50,
        low_thresh: float = 0.20,
        reid_thresh: float = 0.45,
        max_time_lost: int = 30,
        max_targets: int = 16,
    ) -> None:
        self.track_thresh = float(track_thresh)
        self.low_thresh = float(low_thresh)
        self.reid_thresh = float(reid_thresh)
        self.max_time_lost = int(max(1, max_time_lost))
        self.max_targets = int(max(1, max_targets))

        self.tracked_tracks: List[STrack] = []
        self.lost_tracks: List[STrack] = []
        self._next_id: int = 0
        self.frame_id: int = 0

    def reset(self) -> None:
        self.tracked_tracks.clear()
        self.lost_tracks.clear()
        self._next_id = 0
        self.frame_id = 0

    def _allocate_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def update(self, detections: List[TrackDetection]) -> List[STrack]:
        self.frame_id += 1
        valid_dets = [
            d
            for d in detections
            if math.isfinite(float(d.score))
            and len(d.bbox) == 4
            and all(math.isfinite(float(v)) for v in d.bbox)
        ]
        dets_high = [d for d in valid_dets if d.score >= self.track_thresh]
        dets_low = [d for d in valid_dets if self.low_thresh <= d.score < self.track_thresh]

        for trk in self.tracked_tracks:
            trk.predict()
        for trk in self.lost_tracks:
            trk.predict()

        # Tier 1: active tracks <-> high-confidence detections (IoU + 128-D Re-ID anti-swap)
        cost_m1 = compute_iou_distance_matrix(
            [t.bbox for t in self.tracked_tracks],
            [d.bbox for d in dets_high],
        )
        matched_t1: Set[int] = set()
        matched_d1: Set[int] = set()

        if cost_m1.size > 0:
            assign_cost = cost_m1.copy()
            reid_m1 = None
            if any(t.reid_feat is not None for t in self.tracked_tracks) and any(
                d.reid_feat is not None for d in dets_high
            ):
                reid_m1 = compute_cosine_distance_matrix(
                    [t.reid_feat for t in self.tracked_tracks],
                    [d.reid_feat for d in dets_high],
                )
                for r_i, trk in enumerate(self.tracked_tracks):
                    if trk.reid_feat is None:
                        continue
                    for c_i, det in enumerate(dets_high):
                        if det.reid_feat is None:
                            continue
                        if cost_m1[r_i, c_i] <= 0.80:
                            assign_cost[r_i, c_i] = 0.70 * cost_m1[r_i, c_i] + 0.30 * reid_m1[r_i, c_i]

            row_ind, col_ind = linear_sum_assignment_np(assign_cost)
            for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
                if cost_m1[r, c] <= 0.80:
                    if (
                        reid_m1 is not None
                        and self.tracked_tracks[r].reid_feat is not None
                        and dets_high[c].reid_feat is not None
                        and cost_m1[r, c] > 0.30
                        and reid_m1[r, c] > 0.65
                    ):
                        continue
                    self.tracked_tracks[r].update(dets_high[c])
                    matched_t1.add(r)
                    matched_d1.add(c)

        active_tracks = [self.tracked_tracks[i] for i in matched_t1]
        unmatched_t1 = [t for i, t in enumerate(self.tracked_tracks) if i not in matched_t1]
        unmatched_high = [d for j, d in enumerate(dets_high) if j not in matched_d1]

        # Tier 2: unmatched active tracks <-> low-confidence detections (IoU only)
        cost_m2 = compute_iou_distance_matrix([t.bbox for t in unmatched_t1], [d.bbox for d in dets_low])
        matched_t2: Set[int] = set()
        if cost_m2.size > 0:
            row_ind, col_ind = linear_sum_assignment_np(cost_m2)
            for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
                if cost_m2[r, c] <= 0.70:
                    unmatched_t1[r].update(dets_low[c])
                    active_tracks.append(unmatched_t1[r])
                    matched_t2.add(r)

        for i, trk in enumerate(unmatched_t1):
            if i not in matched_t2:
                trk.mark_lost()
                if trk not in self.lost_tracks:
                    self.lost_tracks.append(trk)

        # Tier 3: lost tracks <-> unmatched high-confidence detections via 128-D Re-ID + IoU
        recovered: List[STrack] = []
        remaining_high: List[TrackDetection] = unmatched_high
        if self.lost_tracks and unmatched_high:
            cost_reid = compute_cosine_distance_matrix(
                [t.reid_feat for t in self.lost_tracks],
                [d.reid_feat for d in unmatched_high],
            )
            cost_iou = compute_iou_distance_matrix(
                [t.bbox for t in self.lost_tracks],
                [d.bbox for d in unmatched_high],
            )
            assign_lost = np.ones_like(cost_reid, dtype=np.float32)
            for r_i, lt in enumerate(self.lost_tracks):
                for c_i, ud in enumerate(unmatched_high):
                    if lt.reid_feat is not None and ud.reid_feat is not None:
                        if cost_iou[r_i, c_i] < 0.95:
                            assign_lost[r_i, c_i] = 0.50 * cost_iou[r_i, c_i] + 0.50 * cost_reid[r_i, c_i]
                        else:
                            assign_lost[r_i, c_i] = cost_reid[r_i, c_i]
                    else:
                        assign_lost[r_i, c_i] = cost_iou[r_i, c_i]

            matched_lost: Set[int] = set()
            matched_det: Set[int] = set()
            row_ind, col_ind = linear_sum_assignment_np(assign_lost)
            for r, c in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
                has_reid = self.lost_tracks[r].reid_feat is not None and unmatched_high[c].reid_feat is not None
                if has_reid:
                    fused = 0.50 * float(cost_iou[r, c]) + 0.50 * float(cost_reid[r, c])
                    ok = (cost_reid[r, c] <= self.reid_thresh) or (fused <= 0.55 and cost_reid[r, c] <= 0.55)
                else:
                    ok = cost_iou[r, c] <= 0.70
                if ok:
                    rec = self.lost_tracks[r]
                    rec.update(unmatched_high[c])
                    recovered.append(rec)
                    matched_lost.add(r)
                    matched_det.add(c)

            self.lost_tracks = [t for i, t in enumerate(self.lost_tracks) if i not in matched_lost]
            remaining_high = [d for j, d in enumerate(unmatched_high) if j not in matched_det]

        # Tier 4: spawn new tracks sorted by score * area^0.15 up to max_targets
        if len(remaining_high) > 1:
            remaining_high = sorted(
                remaining_high,
                key=lambda d: float(d.score)
                * (max(1.0, (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1])) ** 0.15),
                reverse=True,
            )

        active_ids = {t.track_id for t in active_tracks} | {t.track_id for t in recovered}
        new_tracks: List[STrack] = []
        for det in remaining_high:
            if len(active_ids) >= self.max_targets:
                break
            trk = STrack(
                track_id=self._allocate_id(),
                bbox=det.bbox,
                score=det.score,
                reid_feat=det.reid_feat,
                det_index=det.det_index,
            )
            trk.last_detection = det
            new_tracks.append(trk)
            active_ids.add(trk.track_id)

        all_active: Dict[int, STrack] = {}
        for trk in active_tracks + recovered + new_tracks:
            if trk.state == TrackState.TRACKED:
                all_active[trk.track_id] = trk
        self.tracked_tracks = list(all_active.values())

        kept_lost: List[STrack] = []
        for trk in self.lost_tracks:
            if trk.track_id in all_active:
                continue
            if trk.time_since_update > self.max_time_lost:
                trk.mark_removed()
            else:
                kept_lost.append(trk)
        self.lost_tracks = kept_lost

        return list(self.tracked_tracks)


@dataclass
class _LockerTrackState:
    age_ema: float
    std_ema: float
    gender_log_odds: float
    range_lo: int
    range_hi: int
    tight_lo: int
    tight_hi: int
    bracket_idx: int
    bracket_name: str
    gender_label: str
    display_gender_pct: int
    frames_observed: int
    last_reid: np.ndarray
    last_probs_101: Optional[np.ndarray]
    last_estimate: Optional[BiometricEstimate] = None


class TargetLocker:
    """
    Temporal stabilizer producing flicker-free **range-only** age & gender HUD labels
    (`25-30y | Female 99%`) across live video frames:
      - Geometric-only quality weighting (`pose` + `det_score`, zero brightness/color bias)
        scaling unit-gain EMA smoothing on age, aleatoric std, and calibrated gender log-odds.
      - Independent boundary hysteresis across ALL 3 age modes (`tight` <=5y [P25, P75] IQR,
        `conformal90`, and 23 fixed `bracket`s) with post-latch `[min_width, max_width]`
        and Conformal-90 clamping.
      - Dual gender anti-jitter: discrete label hysteresis (`±0.35` logit) + HUD percentage
        deadband (`±3%`), preserving raw calibrated `female_probability` & `gender_confidence`.
    """

    def __init__(
        self,
        calibrator: Optional[ConformalAgeCalibrator] = None,
        age_ema_alpha: float = 0.16,
        std_ema_alpha: float = 0.14,
        gender_ema_alpha: Optional[float] = None,
        gender_log_odds_bound: float = 6.0,
        range_hysteresis_years: float = 0.85,
        lock_frames: int = 5,
        *,
        bracket_hysteresis_years: float = 0.50,
        gender_hysteresis_logit: float = 0.35,
        gender_pct_hysteresis: float = 3.0,
        tight_min_width: int = 2,
        tight_max_width: Optional[int] = 5,
        age_display_mode: str = "tight",
        gender_decay: Optional[float] = None,
    ) -> None:
        self.calibrator = calibrator or ConformalAgeCalibrator(
            band_quantiles_90=_DEFAULT_BAND_Q90,
            global_quantile_90=_DEFAULT_GLOBAL_Q90,
            std_floor=0.25,
        )
        if gender_ema_alpha is not None and gender_decay is not None:
            raise ValueError("Specify either 'gender_ema_alpha' or deprecated 'gender_decay', not both.")

        raw_age_alpha = float(age_ema_alpha)
        raw_std_alpha = float(std_ema_alpha)
        if gender_decay is not None:
            raw_gender_decay = float(gender_decay)
            if not math.isfinite(raw_gender_decay):
                raise ValueError(f"gender_decay must be finite; got {gender_decay!r}")
            raw_gender_alpha = 1.0 - raw_gender_decay
        else:
            raw_gender_alpha = 0.18 if gender_ema_alpha is None else float(gender_ema_alpha)
        raw_bound = float(gender_log_odds_bound)
        raw_hyst = float(range_hysteresis_years)
        raw_bracket_hyst = float(bracket_hysteresis_years)
        raw_gender_hyst = float(gender_hysteresis_logit)
        raw_pct_hyst = float(gender_pct_hysteresis)
        raw_lock = float(lock_frames)

        if isinstance(lock_frames, bool) or not math.isfinite(raw_lock) or not raw_lock.is_integer():
            raise ValueError(f"lock_frames must be a finite integer; got {lock_frames!r}")
        min_w = _validate_non_negative_int(tight_min_width, "tight_min_width")
        max_w: Optional[int] = None
        if tight_max_width is not None:
            max_w = _validate_non_negative_int(tight_max_width, "tight_max_width")
            if max_w < min_w:
                raise ValueError(f"tight_max_width ({max_w}) must be >= tight_min_width ({min_w})")
        if not (
            math.isfinite(raw_age_alpha)
            and math.isfinite(raw_std_alpha)
            and math.isfinite(raw_gender_alpha)
            and math.isfinite(raw_bound)
            and math.isfinite(raw_hyst)
            and math.isfinite(raw_bracket_hyst)
            and math.isfinite(raw_gender_hyst)
            and math.isfinite(raw_pct_hyst)
        ):
            raise ValueError(
                f"TargetLocker numeric parameters must be finite; got age={raw_age_alpha!r}, "
                f"std={raw_std_alpha!r}, gender={raw_gender_alpha!r}, bound={raw_bound!r}, "
                f"hysteresis={raw_hyst!r}, bracket_hyst={raw_bracket_hyst!r}, "
                f"gender_hyst={raw_gender_hyst!r}, pct_hyst={raw_pct_hyst!r}"
            )
        mode_norm = str(age_display_mode).strip().lower()
        if mode_norm not in VALID_AGE_DISPLAY_MODES:
            raise ValueError(
                f"Unsupported age_display_mode {age_display_mode!r}; expected one of {VALID_AGE_DISPLAY_MODES}."
            )

        self.age_ema_alpha = float(np.clip(raw_age_alpha, 0.05, 1.0))
        self.std_ema_alpha = float(np.clip(raw_std_alpha, 0.05, 1.0))
        self.gender_ema_alpha = float(np.clip(raw_gender_alpha, 0.05, 1.0))
        self.gender_log_odds_bound = float(max(1.0, raw_bound))
        self.range_hysteresis_years = float(max(0.0, raw_hyst))
        self.bracket_hysteresis_years = float(max(0.0, raw_bracket_hyst))
        self.gender_hysteresis_logit = float(max(0.0, raw_gender_hyst))
        self.gender_pct_hysteresis = float(max(0.0, raw_pct_hyst))
        self.tight_min_width = min_w
        self.tight_max_width = max_w
        self.age_display_mode = mode_norm
        self.lock_frames = int(max(1, int(raw_lock)))
        self._states: Dict[int, _LockerTrackState] = {}

    @staticmethod
    def _compute_quality_weight(
        det_score: Optional[float] = None,
        pose: Optional[HeadPose] = None,
    ) -> float:
        """
        Computes a strictly geometric quality factor `q in [0.18, 1.0]` solely from
        detector confidence (`det_score`) and 5-point head pose (`yaw`, `pitch`, `roll`).
        Uses ZERO brightness, color, or contrast heuristics (Fitzpatrick I-VI neutral).
        """
        if det_score is None and pose is None:
            return 1.0

        q_det = 1.0
        if det_score is not None:
            s = float(det_score)
            if not math.isfinite(s):
                q_det = 0.20
            else:
                q_det = float(np.clip(0.25 + 0.75 * (s - 0.35) / 0.45, 0.20, 1.0))

        q_pose = 1.0
        if pose is not None:
            yaw = abs(float(pose.yaw))
            pitch = abs(float(pose.pitch))
            roll = abs(float(pose.roll))
            if not (math.isfinite(yaw) and math.isfinite(pitch) and math.isfinite(roll)):
                q_pose = 0.25
            else:
                yaw_excess = max(0.0, yaw - 12.0) / 33.0
                pitch_excess = max(0.0, pitch - 12.0) / 28.0
                roll_excess = max(0.0, roll - 15.0) / 35.0
                pose_pen = max(yaw_excess, pitch_excess, 0.7 * roll_excess)
                q_pose = float(np.clip(1.0 - 0.80 * pose_pen, 0.20, 1.0))

        return float(np.clip(q_det * q_pose, 0.18, 1.0))

    @staticmethod
    def _sanitize_probs_101(probs: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if probs is None:
            return None
        arr = np.asarray(probs, dtype=np.float32).reshape(-1)
        if arr.shape != (101,) or not np.all(np.isfinite(arr)):
            return None
        arr = np.maximum(arr, 0.0)
        total = float(np.sum(arr))
        if not math.isfinite(total) or total <= 1e-12:
            return None
        return (arr / total).astype(np.float32)

    @staticmethod
    def _sanitize_reid(reid: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if reid is None:
            return None
        arr = np.asarray(reid, dtype=np.float32).ravel()
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return None
        return arr.copy()

    def reset(self) -> None:
        self._states.clear()

    def prune_inactive(self, active_track_ids: Iterable[int]) -> None:
        active = {int(tid) for tid in active_track_ids}
        for tid in [k for k in self._states if k not in active]:
            self._states.pop(tid, None)

    def get_cached(self, track_id: int) -> Optional[Tuple[BiometricEstimate, bool, int]]:
        """
        Read-only lookup returning `(smoothed_estimate, is_locked, frames_observed)` for an
        existing track without modifying EMA state or incrementing `frames_observed`.
        Used for ByteTrack Tier-2 IoU-matched tracks under brief detector score dips.
        """
        state = self._states.get(int(track_id))
        if state is None or state.last_estimate is None:
            return None
        is_locked = state.frames_observed >= self.lock_frames
        return state.last_estimate, is_locked, state.frames_observed

    def update(
        self,
        track_id: int,
        estimate: BiometricEstimate,
        det_score: Optional[float] = None,
        pose: Optional[HeadPose] = None,
    ) -> Tuple[BiometricEstimate, bool, int]:
        """
        Smooths `estimate` temporally for `track_id` and returns:
            (smoothed_estimate, is_locked, frames_observed)
        """
        tid = int(track_id)
        age_val = float(estimate.age_expected)
        std_val = float(estimate.aleatoric_std)
        g_logit_val = float(estimate.gender_logit)
        all_finite = math.isfinite(age_val) and math.isfinite(std_val) and std_val >= 0.0 and math.isfinite(g_logit_val)

        if tid not in self._states:
            if not all_finite:
                raise ValueError(
                    f"Initial TargetLocker estimate must be finite; got "
                    f"age={age_val!r}, std={std_val!r}, gender_logit={g_logit_val!r}"
                )
            age_clamped = float(np.clip(age_val, 0.0, 100.0))
            std_clamped = float(np.clip(std_val, self.calibrator.std_floor, 25.0))
            init_lo = float(
                np.clip(g_logit_val, -self.gender_log_odds_bound, self.gender_log_odds_bound)
            )
            clean_probs = self._sanitize_probs_101(estimate.age_probs_101)
            clean_reid = self._sanitize_reid(estimate.reid_embedding)

            conf_iv = self.calibrator.predict_interval(
                pred_age=age_clamped,
                aleatoric_std=std_clamped,
            )
            tight_lo, tight_hi, _, _ = compute_tight_age_interval(
                expected_age=age_clamped,
                probs_101=clean_probs,
                conformal_interval=conf_iv,
                min_width=self.tight_min_width,
                max_width=self.tight_max_width,
            )
            bracket_name, bracket_idx, bracket_conf, probs_23 = decode_age_bracket_23(
                expected_age=age_clamped,
                probs_101=clean_probs,
            )
            p_female = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, init_lo)))))
            gender_label = "Female" if init_lo >= 0.0 else "Male"
            gender_conf = max(0.5, p_female if gender_label == "Female" else (1.0 - p_female))
            display_pct = max(50, min(100, _round_half_up_int(gender_conf * 100.0)))

            state = _LockerTrackState(
                age_ema=age_clamped,
                std_ema=std_clamped,
                gender_log_odds=init_lo,
                range_lo=conf_iv.age_lo,
                range_hi=conf_iv.age_hi,
                tight_lo=tight_lo,
                tight_hi=tight_hi,
                bracket_idx=bracket_idx,
                bracket_name=bracket_name,
                gender_label=gender_label,
                display_gender_pct=display_pct,
                frames_observed=1,
                last_reid=(clean_reid if clean_reid is not None else np.zeros(128, dtype=np.float32)),
                last_probs_101=clean_probs,
            )
            self._states[tid] = state
        else:
            state = self._states[tid]
            if not all_finite:
                if state.last_estimate is not None:
                    return state.last_estimate, (state.frames_observed >= self.lock_frames), state.frames_observed
                conf_iv = self.calibrator.predict_interval(pred_age=state.age_ema, aleatoric_std=state.std_ema)
                _, _, _, probs_23 = decode_age_bracket_23(expected_age=state.age_ema, probs_101=state.last_probs_101)
                bracket_conf = float(probs_23[state.bracket_idx])
                p_female = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, state.gender_log_odds)))))
                gender_conf = max(0.5, p_female if state.gender_label == "Female" else (1.0 - p_female))
            else:
                state.frames_observed += 1
                q = self._compute_quality_weight(det_score=det_score, pose=pose)
                a_age = min(1.0, max(self.age_ema_alpha, 1.0 / float(state.frames_observed)) * q)
                a_std = min(1.0, max(self.std_ema_alpha, 1.0 / float(state.frames_observed)) * q)
                a_g = min(1.0, max(self.gender_ema_alpha, 1.0 / float(state.frames_observed)) * q)

                age_clamped = float(np.clip(age_val, 0.0, 100.0))
                std_clamped = float(np.clip(std_val, self.calibrator.std_floor, 25.0))
                g_logit_clipped = float(
                    np.clip(g_logit_val, -self.gender_log_odds_bound, self.gender_log_odds_bound)
                )
                state.age_ema = float(np.clip(a_age * age_clamped + (1.0 - a_age) * state.age_ema, 0.0, 100.0))
                state.std_ema = float(
                    np.clip(
                        a_std * std_clamped + (1.0 - a_std) * state.std_ema,
                        self.calibrator.std_floor,
                        25.0,
                    )
                )
                state.gender_log_odds = float(
                    np.clip(
                        a_g * g_logit_clipped + (1.0 - a_g) * state.gender_log_odds,
                        -self.gender_log_odds_bound,
                        self.gender_log_odds_bound,
                    )
                )
                clean_reid = self._sanitize_reid(estimate.reid_embedding)
                if clean_reid is not None:
                    state.last_reid = clean_reid
                clean_probs = self._sanitize_probs_101(estimate.age_probs_101)
                if clean_probs is not None:
                    if state.last_probs_101 is None:
                        state.last_probs_101 = clean_probs
                    else:
                        blended = a_age * clean_probs + (1.0 - a_age) * state.last_probs_101
                        state.last_probs_101 = (blended / max(float(np.sum(blended)), 1e-12)).astype(np.float32)

                # Single Conformal-90 prediction per update
                conf_iv = self.calibrator.predict_interval(
                    pred_age=state.age_ema,
                    aleatoric_std=state.std_ema,
                )

                # 1. Conformal-90 boundary deadband hysteresis
                raw_lo_f = max(0.0, min(100.0, state.age_ema - conf_iv.quantile_90 * conf_iv.sigma))
                raw_hi_f = max(raw_lo_f, min(100.0, state.age_ema + conf_iv.quantile_90 * conf_iv.sigma))
                if abs(raw_lo_f - float(state.range_lo)) >= (0.5 + self.range_hysteresis_years):
                    state.range_lo = conf_iv.age_lo
                if abs(raw_hi_f - float(state.range_hi)) >= (0.5 + self.range_hysteresis_years):
                    state.range_hi = conf_iv.age_hi
                if state.range_hi < state.range_lo:
                    state.range_lo, state.range_hi = conf_iv.age_lo, conf_iv.age_hi

                # 2. Tight <=5y ([P25, P75] IQR) boundary deadband hysteresis + post-latch clamping & width bounds
                c_lo, c_hi = state.range_lo, state.range_hi
                latched_conf_iv = ConformalInterval(
                    age_lo=c_lo,
                    age_hi=c_hi,
                    label=f"{c_lo}-{c_hi}y",
                    age_band=conf_iv.age_band,
                    quantile_90=conf_iv.quantile_90,
                    sigma=conf_iv.sigma,
                )
                cand_t_lo, cand_t_hi, raw_t_lo, raw_t_hi = compute_tight_age_interval(
                    expected_age=state.age_ema,
                    probs_101=state.last_probs_101,
                    conformal_interval=latched_conf_iv,
                    min_width=self.tight_min_width,
                    max_width=self.tight_max_width,
                )
                t_lo, t_hi = state.tight_lo, state.tight_hi
                if abs(raw_t_lo - float(t_lo)) >= (0.5 + self.range_hysteresis_years):
                    t_lo = cand_t_lo
                if abs(raw_t_hi - float(t_hi)) >= (0.5 + self.range_hysteresis_years):
                    t_hi = cand_t_hi
                t_lo = max(c_lo, min(c_hi, t_lo))
                t_hi = max(c_lo, min(c_hi, t_hi))
                if t_hi < t_lo:
                    t_lo, t_hi = cand_t_lo, cand_t_hi
                t_lo, t_hi = _enforce_min_width(
                    t_lo,
                    t_hi,
                    center=state.age_ema,
                    min_width=self.tight_min_width,
                    bound_lo=c_lo,
                    bound_hi=c_hi,
                )
                if self.tight_max_width is not None:
                    t_lo, t_hi = _enforce_max_width(
                        t_lo,
                        t_hi,
                        center=0.5 * (raw_t_lo + raw_t_hi),
                        max_width=self.tight_max_width,
                        bound_lo=c_lo,
                        bound_hi=c_hi,
                    )
                state.tight_lo = t_lo
                state.tight_hi = t_hi

                # 3. 23-bracket deadband hysteresis around nominal .5 boundaries
                cand_b_name, cand_b_idx, _, probs_23 = decode_age_bracket_23(
                    expected_age=state.age_ema,
                    probs_101=state.last_probs_101,
                )
                _, cur_b_lo, cur_b_hi = FINE_AGE_INTERVALS[state.bracket_idx]
                if (
                    state.age_ema < (float(cur_b_lo) - 0.5 - self.bracket_hysteresis_years)
                    or state.age_ema >= (float(cur_b_hi) + 0.5 + self.bracket_hysteresis_years)
                ):
                    state.bracket_idx = cand_b_idx
                    state.bracket_name = cand_b_name
                bracket_conf = float(probs_23[state.bracket_idx])

                # 4. Gender discrete-label hysteresis + HUD % deadband (raw floats remain strictly calibrated)
                p_female = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, state.gender_log_odds)))))
                prev_gender = state.gender_label
                if state.gender_label == "Female":
                    if state.gender_log_odds <= -self.gender_hysteresis_logit:
                        state.gender_label = "Male"
                else:
                    if state.gender_log_odds >= self.gender_hysteresis_logit:
                        state.gender_label = "Female"
                gender_flipped = state.gender_label != prev_gender
                gender_conf = max(0.5, p_female if state.gender_label == "Female" else (1.0 - p_female))

                raw_pct_f = float(np.clip(gender_conf * 100.0, 50.0, 100.0))
                if gender_flipped or abs(raw_pct_f - float(state.display_gender_pct)) >= self.gender_pct_hysteresis:
                    state.display_gender_pct = max(50, min(100, _round_half_up_int(raw_pct_f)))

        smoothed = BiometricEstimate(
            age_expected=state.age_ema,
            age_range_90=(state.range_lo, state.range_hi),
            age_range_label=f"{state.range_lo}-{state.range_hi}y",
            age_bracket_23=state.bracket_name,
            age_bracket_index=state.bracket_idx,
            age_bracket_confidence=bracket_conf,
            age_band_conformal=conf_iv.age_band,
            aleatoric_std=conf_iv.sigma,
            conformal_quantile_90=conf_iv.quantile_90,
            gender=state.gender_label,
            gender_confidence=gender_conf,
            female_probability=p_female,
            gender_logit=state.gender_log_odds,
            reid_embedding=state.last_reid,
            age_probs_101=state.last_probs_101,
            age_interval_probs_23=probs_23,
            age_range_tight=(state.tight_lo, state.tight_hi),
            age_display_mode=self.age_display_mode,
            hud_gender_pct=state.display_gender_pct,
        )
        state.last_estimate = smoothed
        is_locked = state.frames_observed >= self.lock_frames
        return smoothed, is_locked, state.frames_observed
