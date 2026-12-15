"""
Multi-Face ByteTracker (128-D Re-ID) & Range-Only Temporal TargetLocker
=======================================================================
100% pure-NumPy (zero SciPy / zero PyTorch dependency):
  1. Exact Hungarian linear sum assignment (`linear_sum_assignment_np`).
  2. Two-tier ByteTrack with Joseph-stabilized constant-velocity Kalman box filter
     and 128-D Re-ID cosine appearance matching & occlusion recovery.
  3. `TargetLocker` temporal EMA smoothing for rock-solid **range-only** Conformal-90
     age display (`22-34y | Female 99%`) with boundary deadband hysteresis and
     calibration-preserving unit-gain EMA gender log-odds smoothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from .conformal import ConformalAgeCalibrator, decode_age_bracket_23
from .types import BiometricEstimate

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
            for r, c in zip(row_ind.tolist(), col_ind.tolist()):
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
            for r, c in zip(row_ind.tolist(), col_ind.tolist()):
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
            for r, c in zip(row_ind.tolist(), col_ind.tolist()):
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
    frames_observed: int
    last_reid: np.ndarray
    last_probs_101: Optional[np.ndarray]


class TargetLocker:
    """
    Temporal stabilizer producing flicker-free **range-only** Conformal-90 HUD labels
    (`22-34y | Female 99%`) across live video frames:
      - EMA smoothing on expected age and raw aleatoric std (zero std inflation).
      - Conformal-90 interval with ±0.6y boundary hysteresis deadband so range endpoints
        do not jitter frame-to-frame.
      - Calibration-preserving unit-gain EMA on gender log-odds (`alpha=0.25`, `[-6, 6]`),
        suppressing single-frame glitches without inflating uncertain probabilities.
    """

    def __init__(
        self,
        calibrator: Optional[ConformalAgeCalibrator] = None,
        age_ema_alpha: float = 0.25,
        std_ema_alpha: float = 0.20,
        gender_ema_alpha: Optional[float] = None,
        gender_log_odds_bound: float = 6.0,
        range_hysteresis_years: float = 0.60,
        lock_frames: int = 5,
        *,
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
            raw_gender_alpha = 0.25 if gender_ema_alpha is None else float(gender_ema_alpha)
        raw_bound = float(gender_log_odds_bound)
        raw_hyst = float(range_hysteresis_years)
        raw_lock = float(lock_frames)
        if isinstance(lock_frames, bool) or not math.isfinite(raw_lock) or not raw_lock.is_integer():
            raise ValueError(f"lock_frames must be a finite integer; got {lock_frames!r}")
        if not (
            math.isfinite(raw_age_alpha)
            and math.isfinite(raw_std_alpha)
            and math.isfinite(raw_gender_alpha)
            and math.isfinite(raw_bound)
            and math.isfinite(raw_hyst)
        ):
            raise ValueError(
                f"TargetLocker numeric parameters must be finite; got age={raw_age_alpha!r}, "
                f"std={raw_std_alpha!r}, gender={raw_gender_alpha!r}, "
                f"bound={raw_bound!r}, hysteresis={raw_hyst!r}"
            )
        self.age_ema_alpha = float(np.clip(raw_age_alpha, 0.05, 1.0))
        self.std_ema_alpha = float(np.clip(raw_std_alpha, 0.05, 1.0))
        self.gender_ema_alpha = float(np.clip(raw_gender_alpha, 0.05, 1.0))
        self.gender_log_odds_bound = float(max(1.0, raw_bound))
        self.range_hysteresis_years = float(max(0.0, raw_hyst))
        self.lock_frames = int(max(1, int(raw_lock)))
        self._states: Dict[int, _LockerTrackState] = {}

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
        active = set(int(tid) for tid in active_track_ids)
        for tid in [k for k in self._states if k not in active]:
            self._states.pop(tid, None)

    def update(self, track_id: int, estimate: BiometricEstimate) -> Tuple[BiometricEstimate, bool, int]:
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
            conf_iv = self.calibrator.predict_interval(
                pred_age=age_clamped,
                aleatoric_std=std_clamped,
            )
            clean_reid = self._sanitize_reid(estimate.reid_embedding)
            state = _LockerTrackState(
                age_ema=age_clamped,
                std_ema=std_clamped,
                gender_log_odds=init_lo,
                range_lo=conf_iv.age_lo,
                range_hi=conf_iv.age_hi,
                frames_observed=1,
                last_reid=(clean_reid if clean_reid is not None else np.zeros(128, dtype=np.float32)),
                last_probs_101=self._sanitize_probs_101(estimate.age_probs_101),
            )
            self._states[tid] = state
        else:
            state = self._states[tid]
            if all_finite:
                state.frames_observed += 1
                a_age = max(self.age_ema_alpha, 1.0 / float(state.frames_observed))
                a_std = max(self.std_ema_alpha, 1.0 / float(state.frames_observed))
                a_g = max(self.gender_ema_alpha, 1.0 / float(state.frames_observed))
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

                conf_iv = self.calibrator.predict_interval(
                    pred_age=state.age_ema,
                    aleatoric_std=state.std_ema,
                )
                # Apply deadband hysteresis to range endpoints so live HUD never flickers by +/-1y
                raw_lo_f = state.age_ema - conf_iv.quantile_90 * conf_iv.sigma
                raw_hi_f = state.age_ema + conf_iv.quantile_90 * conf_iv.sigma
                if abs(raw_lo_f - float(state.range_lo)) >= (0.5 + self.range_hysteresis_years):
                    state.range_lo = conf_iv.age_lo
                if abs(raw_hi_f - float(state.range_hi)) >= (0.5 + self.range_hysteresis_years):
                    state.range_hi = conf_iv.age_hi
                if state.range_hi < state.range_lo:
                    state.range_lo, state.range_hi = conf_iv.age_lo, conf_iv.age_hi

        conf_now = self.calibrator.predict_interval(pred_age=state.age_ema, aleatoric_std=state.std_ema)
        bracket_name, bracket_idx, bracket_conf, probs_23 = decode_age_bracket_23(
            expected_age=state.age_ema,
            probs_101=state.last_probs_101,
        )
        p_female = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, state.gender_log_odds)))))
        gender = "Female" if p_female >= 0.5 else "Male"
        gender_conf = p_female if gender == "Female" else (1.0 - p_female)

        smoothed = BiometricEstimate(
            age_expected=state.age_ema,
            age_range_90=(state.range_lo, state.range_hi),
            age_range_label=f"{state.range_lo}-{state.range_hi}y",
            age_bracket_23=bracket_name,
            age_bracket_index=bracket_idx,
            age_bracket_confidence=bracket_conf,
            age_band_conformal=conf_now.age_band,
            aleatoric_std=conf_now.sigma,
            conformal_quantile_90=conf_now.quantile_90,
            gender=gender,
            gender_confidence=gender_conf,
            female_probability=p_female,
            gender_logit=state.gender_log_odds,
            reid_embedding=state.last_reid,
            age_probs_101=state.last_probs_101,
            age_interval_probs_23=probs_23,
        )
        is_locked = state.frames_observed >= self.lock_frames
        return smoothed, is_locked, state.frames_observed
