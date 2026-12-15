"""
Unified Torch-Free Biometric Pipeline (Single Source of Truth for CLI & HUD)
============================================================================
Composes:
  1. `SCRFDDetector` (`scrfd_10g.onnx`, fixed 640x640 letterbox, fail-closed `[]`)
  2. Exact `align_face_224` (unweighted Umeyama -> `ARCFACE_CANONICAL_224`, `INTER_LANCZOS4`)
  3. `FlagshipEstimator` (`chronos_v2_flagship.onnx`, OpenVINO CPU `f32` / ORT, Conformal-90)
  4. `ByteTracker` (128-D Re-ID cosine matching) + `OneEuroLandmarkFilter` + `TargetLocker`

Provides both synchronous (`BiometricPipeline`) and non-blocking single-worker
background video processing (`AsyncBiometricPipeline`) with range-only HUD drawing.
"""

from __future__ import annotations

import inspect
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .estimator import FlagshipEstimator
from .geometry import (
    OneEuroLandmarkFilter,
    align_face_224,
    estimate_head_pose,
    normalize_bgr_uint8,
)
from .models import DEFAULT_MODELS_DIR
from .scrfd import SCRFDDetector
from .tracker import ByteTracker, TargetLocker, TrackDetection
from .types import VALID_AGE_DISPLAY_MODES, BiometricEstimate, BoundingBox, TrackedFace

_AGE_MODE_HUD_NAMES: Dict[str, str] = {
    "tight": "Tight <=5y",
    "bracket": "Bracket 23",
    "conformal90": "Conformal 90%",
}


def _estimate_is_finite(est: BiometricEstimate) -> bool:
    return (
        math.isfinite(float(est.age_expected))
        and math.isfinite(float(est.aleatoric_std))
        and float(est.aleatoric_std) >= 0.0
        and math.isfinite(float(est.gender_logit))
    )


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


class BiometricPipeline:
    """
    Unified synchronous biometric pipeline for single images, folders, video files, and webcam streams.
    """

    def __init__(
        self,
        models_dir: Optional[str | Path] = None,
        detector_backend: str = "auto",
        estimator_backend: str = "auto",
        backend: Optional[str] = None,
        conf_threshold: float = 0.50,
        nms_threshold: float = 0.40,
        min_face_px: int = 48,
        flip_tta: bool = False,
        max_targets: int = 16,
        num_threads: Optional[int] = None,
        verify_sha256: bool = True,
        age_mode: str = "tight",
        detector: Optional[SCRFDDetector] = None,
        estimator: Optional[FlagshipEstimator] = None,
    ) -> None:
        mode_norm = str(age_mode).strip().lower()
        if mode_norm not in VALID_AGE_DISPLAY_MODES:
            raise ValueError(f"Unsupported age_mode {age_mode!r}; expected one of {VALID_AGE_DISPLAY_MODES}.")

        base_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        det_be = backend if backend is not None else detector_backend
        est_be = backend if backend is not None else estimator_backend

        self.conf_threshold = float(conf_threshold)
        self.age_mode = mode_norm
        self.detector = detector or SCRFDDetector(
            models_dir=base_dir,
            backend=det_be,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
            min_face_px=min_face_px,
            num_threads=num_threads,
            verify_sha256=verify_sha256,
        )
        self.estimator = estimator or FlagshipEstimator(
            models_dir=base_dir,
            backend=est_be,
            flip_tta=flip_tta,
            num_threads=num_threads,
            verify_sha256=verify_sha256,
        )
        self.tracker = ByteTracker(track_thresh=conf_threshold, max_targets=max_targets)
        self.locker = TargetLocker(
            calibrator=self.estimator.calibrator,
            age_display_mode=self.age_mode,
        )
        self._landmark_filters: Dict[int, OneEuroLandmarkFilter] = {}
        self._det_accepts_conf, self._det_accepts_max_faces = self._inspect_detector_kwargs()

    def _inspect_detector_kwargs(self) -> Tuple[bool, bool]:
        try:
            sig = inspect.signature(self.detector.detect)
        except (TypeError, ValueError):
            return False, False
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        return (has_var_kw or "conf_threshold" in params), (has_var_kw or "max_faces" in params)

    def reset_tracking(self) -> None:
        """Clears tracker, landmark filters, and temporal TargetLocker state."""
        self.tracker.reset()
        self.locker.reset()
        self._landmark_filters.clear()

    def _prune_dead_tracks(self) -> None:
        """Prunes TargetLocker and landmark filters only for tracks expired from both tracked and lost pools."""
        alive_ids = {t.track_id for t in self.tracker.tracked_tracks} | {
            t.track_id for t in self.tracker.lost_tracks
        }
        self.locker.prune_inactive(alive_ids)
        for tid in list(self._landmark_filters.keys()):
            if tid not in alive_ids:
                self._landmark_filters.pop(tid, None)

    def process_image(
        self,
        image_bgr: np.ndarray,
        flip_tta: Optional[bool] = None,
    ) -> List[TrackedFace]:
        """
        Stateless single-image inference: SCRFD-10G -> exact REF_224 alignment -> Flagship V2 -> Conformal-90.
        Returns `[]` on unreadable/blank/zero-face images (fail-closed).
        """
        try:
            norm_img = normalize_bgr_uint8(image_bgr)
        except ValueError:
            return []

        detections = self.detector.detect(norm_img)
        if not detections:
            return []

        aligned_crops = [align_face_224(norm_img, det.landmarks)[0] for det in detections]
        estimates = self.estimator.predict_batch(aligned_crops, flip_tta=flip_tta)

        results: List[TrackedFace] = []
        for idx, (det, est) in enumerate(zip(detections, estimates, strict=True), start=1):
            if not _estimate_is_finite(est):
                continue
            est.age_display_mode = self.age_mode
            pose = det.pose if det.pose is not None else estimate_head_pose(det.landmarks)
            results.append(
                TrackedFace(
                    track_id=idx,
                    bbox=det.bbox,
                    landmarks=det.landmarks,
                    score=det.score,
                    pose=pose,
                    estimate=est,
                    hud_label=est.hud_label(self.age_mode),
                    is_locked=True,
                    frames_observed=1,
                )
            )
        return results

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
        flip_tta: Optional[bool] = None,
    ) -> List[TrackedFace]:
        """
        Stateful video/webcam frame processing:
        SCRFD-10G (with active ByteTrack Tier-2 low-score tracking) -> REF_224 alignment ->
        Flagship V2 (high-conf detections only) -> ByteTracker -> One-Euro landmark smoothing ->
        TargetLocker anti-jitter temporal stabilization.
        """
        try:
            norm_frame = normalize_bgr_uint8(frame_bgr)
        except ValueError:
            self.tracker.update([])
            self._prune_dead_tracks()
            return []

        detect_kwargs: Dict[str, Any] = {}
        if self.tracker.tracked_tracks and self._det_accepts_conf:
            detect_kwargs["conf_threshold"] = min(self.conf_threshold, self.tracker.low_thresh)
        if self._det_accepts_max_faces:
            detect_kwargs["max_faces"] = max(self.tracker.max_targets * 2, 16)

        detections = self.detector.detect(norm_frame, **detect_kwargs)
        if not detections:
            self.tracker.update([])
            self._prune_dead_tracks()
            return []

        now = time.monotonic() if timestamp is None else float(timestamp)

        # Run heavy Flagship V2 estimator ONLY for high-confidence detections (zero wasted CPU on Tier-2 boxes)
        high_indices = [i for i, det in enumerate(detections) if float(det.score) >= self.conf_threshold]
        estimates_by_det: Dict[int, BiometricEstimate] = {}
        if high_indices:
            aligned_crops = [align_face_224(norm_frame, detections[i].landmarks)[0] for i in high_indices]
            high_estimates = self.estimator.predict_batch(aligned_crops, flip_tta=flip_tta)
            for det_idx, est in zip(high_indices, high_estimates, strict=True):
                estimates_by_det[det_idx] = est

        track_inputs: List[TrackDetection] = []
        for i, det in enumerate(detections):
            if i in estimates_by_det:
                reid_feat = estimates_by_det[i].reid_embedding
            elif float(det.score) >= self.tracker.low_thresh:
                reid_feat = None
            else:
                continue
            track_inputs.append(
                TrackDetection(
                    bbox=det.bbox.to_xyxy(),
                    score=det.score,
                    reid_feat=reid_feat,
                    landmarks=det.landmarks,
                    det_index=i,
                )
            )

        active_tracks = self.tracker.update(track_inputs)
        self._prune_dead_tracks()

        faces: List[TrackedFace] = []
        for trk in active_tracks:
            det_i = trk.last_det_index
            if det_i < 0 or det_i >= len(detections):
                continue
            raw_det = detections[det_i]

            lm_filter = self._landmark_filters.setdefault(trk.track_id, OneEuroLandmarkFilter())
            smooth_lms = lm_filter.filter(raw_det.landmarks, timestamp=now)
            pose = estimate_head_pose(smooth_lms)

            if det_i in estimates_by_det:
                raw_est = estimates_by_det[det_i]
                try:
                    smooth_est, is_locked, frames_obs = self.locker.update(
                        trk.track_id,
                        raw_est,
                        det_score=raw_det.score,
                        pose=pose,
                    )
                except ValueError:
                    # Corrupted non-finite initial estimate on frame 1: skip safely without crashing pipeline
                    continue
            else:
                # ByteTrack Tier-2 IoU-matched track: read-only cached estimate (zero EMA drift / zero ghost boxes)
                cached = self.locker.get_cached(trk.track_id)
                if cached is None:
                    continue
                smooth_est, is_locked, frames_obs = cached

            x1, y1, x2, y2 = trk.bbox
            faces.append(
                TrackedFace(
                    track_id=trk.track_id,
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, score=trk.score),
                    landmarks=smooth_lms,
                    score=trk.score,
                    pose=pose,
                    estimate=smooth_est,
                    hud_label=smooth_est.hud_label(self.age_mode),
                    is_locked=is_locked,
                    frames_observed=frames_obs,
                )
            )
        return faces


class AsyncBiometricPipeline:
    """
    Non-blocking single-worker background wrapper around `BiometricPipeline` for smooth webcam HUDs.
    Always processes the latest submitted frame (dropping stale queued frames to guarantee low latency).
    """

    def __init__(self, pipeline: BiometricPipeline) -> None:
        self.pipeline = pipeline
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_frame: Optional[Tuple[np.ndarray, float]] = None
        self._latest_faces: List[TrackedFace] = []
        self._latest_infer_ms: float = 0.0
        self._reset_gen: int = 0
        self._reset_pending: bool = False
        self._last_error: Optional[Exception] = None
        self._worker = threading.Thread(target=self._run_loop, name="chronos-infer-worker", daemon=True)
        self._worker.start()

    def __enter__(self) -> "AsyncBiometricPipeline":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def last_error(self) -> Optional[Exception]:
        with self._lock:
            return self._last_error

    def submit(self, frame_bgr: np.ndarray, timestamp: Optional[float] = None) -> None:
        if self._stop_event.is_set():
            return
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return
        now = time.monotonic() if timestamp is None else float(timestamp)
        with self._lock:
            if self._stop_event.is_set():
                return
            self._pending_frame = (frame_bgr.copy(), now)
        self._event.set()

    def latest(self) -> Tuple[List[TrackedFace], float]:
        with self._lock:
            return list(self._latest_faces), float(self._latest_infer_ms)

    def reset_tracking(self) -> None:
        """
        Thread-safe generation-fenced reset: clears published & queued frames immediately
        and schedules `pipeline.reset_tracking()` strictly on the worker thread so in-flight
        pre-reset frames can never race with tracker state or overwrite cleared results.
        """
        with self._lock:
            self._reset_gen += 1
            self._reset_pending = True
            self._pending_frame = None
            self._latest_faces = []
            self._latest_infer_ms = 0.0
        self._event.set()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._event.wait(timeout=0.05):
                continue
            self._event.clear()
            with self._lock:
                do_reset = self._reset_pending
                self._reset_pending = False
                item = self._pending_frame
                self._pending_frame = None
                gen = self._reset_gen
            if do_reset:
                try:
                    self.pipeline.reset_tracking()
                except Exception as exc:
                    with self._lock:
                        self._last_error = exc
            if item is None:
                continue
            frame, ts = item
            t0 = time.perf_counter()
            try:
                faces = self.pipeline.process_frame(frame, timestamp=ts)
            except Exception as exc:
                with self._lock:
                    self._last_error = exc
                continue
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._last_error = None
                if self._reset_gen == gen:
                    self._latest_faces = faces
                    self._latest_infer_ms = elapsed_ms

    def close(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._pending_frame = None
        self._event.set()
        self._worker.join(timeout=5.0)


def draw_range_hud(
    frame_bgr: np.ndarray,
    faces: List[TrackedFace],
    fps: Optional[float] = None,
    infer_ms: Optional[float] = None,
    draw_landmarks: bool = False,
    age_mode: Optional[str] = None,
    mirrored: bool = False,
) -> np.ndarray:
    """
    Renders a clean **range-only** visual overlay (`25-30y | Female 99%`) onto a copy of `frame_bgr`.
    Never renders noisy exact single-year point ages on the HUD.
    """
    canvas = frame_bgr.copy()
    img_h, img_w = canvas.shape[:2]
    if img_h == 0 or img_w == 0:
        return canvas

    occupied_pills: List[Tuple[int, int, int, int]] = []
    status_text: Optional[str] = None
    status_rect: Optional[Tuple[int, int, int, int]] = None
    status_th = 0

    if fps is not None and math.isfinite(float(fps)):
        status_text = f"FPS {float(fps):4.1f}"
        if infer_ms is not None and math.isfinite(float(infer_ms)) and float(infer_ms) > 0.0:
            status_text += f" | Infer {float(infer_ms):5.1f} ms"
        if age_mode is not None:
            mode_key = str(age_mode).strip().lower()
            status_text += f" | {_AGE_MODE_HUD_NAMES.get(mode_key, mode_key)}"
        if mirrored:
            status_text += " | Mirror"
        (s_tw, status_th), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        status_rect = (10, 10, min(img_w - 1, 22 + s_tw), min(img_h - 1, 22 + status_th))
        occupied_pills.append(status_rect)

    res_scale = float(np.clip(min(img_w, img_h) / 720.0, 0.75, 1.35))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.56 * res_scale
    thickness = max(1, int(round(1.8 * res_scale)))
    pad_x = max(5, int(round(7 * res_scale)))
    pad_y = max(4, int(round(5 * res_scale)))

    for face in faces:
        if not (
            math.isfinite(float(face.bbox.x1))
            and math.isfinite(float(face.bbox.y1))
            and math.isfinite(float(face.bbox.x2))
            and math.isfinite(float(face.bbox.y2))
        ):
            continue
        x1 = max(0, min(img_w - 1, int(round(face.bbox.x1))))
        y1 = max(0, min(img_h - 1, int(round(face.bbox.y1))))
        x2 = max(x1 + 1, min(img_w, int(round(face.bbox.x2))))
        y2 = max(y1 + 1, min(img_h, int(round(face.bbox.y2))))

        is_female = face.estimate is not None and face.estimate.gender == "Female"
        accent = (210, 110, 240) if is_female else (240, 185, 65)

        # Clean bounding box + crisp corner accents
        cv2.rectangle(canvas, (x1, y1), (x2, y2), accent, 2, cv2.LINE_AA)
        corner = max(8, min(20, int(0.16 * min(x2 - x1, y2 - y1))))
        for cx, cy, dx, dy in (
            (x1, y1, corner, corner),
            (x2, y1, -corner, corner),
            (x1, y2, corner, -corner),
            (x2, y2, -corner, -corner),
        ):
            cv2.line(canvas, (cx, cy), (cx + dx, cy), accent, 3, cv2.LINE_AA)
            cv2.line(canvas, (cx, cy), (cx, cy + dy), accent, 3, cv2.LINE_AA)

        if draw_landmarks and face.landmarks is not None:
            for lx, ly in face.landmarks:
                if math.isfinite(float(lx)) and math.isfinite(float(ly)):
                    px = max(0, min(img_w - 1, int(round(float(lx)))))
                    py = max(0, min(img_h - 1, int(round(float(ly)))))
                    cv2.circle(canvas, (px, py), 2, (80, 245, 160), -1, cv2.LINE_AA)

        if age_mode is not None and face.estimate is not None:
            label = face.estimate.hud_label(age_mode=age_mode)
        else:
            label = face.hud_label or (face.estimate.hud_label() if face.estimate is not None else f"ID {face.track_id}")

        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        pill_w = tw + 2 * pad_x
        pill_h = th + 2 * pad_y

        bx1 = max(0, min(x1, max(0, img_w - pill_w)))
        bx2 = min(img_w, bx1 + pill_w)

        # Build candidate vertical placements (above box -> stacked upward -> below box -> inside top)
        # to avoid overlapping the FPS bar or other faces' pills in crowded scenes.
        candidates: List[Tuple[int, int]] = []
        if y1 >= pill_h + 2:
            candidates.append((y1 - pill_h - 2, y1 - 2))
            if y1 >= 2 * pill_h + 6:
                candidates.append((y1 - 2 * pill_h - 6, y1 - pill_h - 6))
        if y2 + pill_h + 2 <= img_h:
            candidates.append((y2 + 2, y2 + pill_h + 2))
        fallback_y1 = min(max(0, y1), max(0, img_h - pill_h))
        candidates.append((fallback_y1, min(img_h, fallback_y1 + pill_h)))

        chosen_y1, chosen_y2 = candidates[0]
        for cy1, cy2 in candidates:
            rect = (bx1, cy1, bx2, cy2)
            if not any(_rects_overlap(rect, occ) for occ in occupied_pills):
                chosen_y1, chosen_y2 = cy1, cy2
                break
        occupied_pills.append((bx1, chosen_y1, bx2, chosen_y2))

        text_y = max(chosen_y1 + th + pad_y - 1, min(chosen_y2 - baseline, chosen_y2 - 3))

        # Dark pill background with accent left bar
        cv2.rectangle(canvas, (bx1, chosen_y1), (bx2, chosen_y2), (24, 24, 30), -1)
        cv2.rectangle(canvas, (bx1, chosen_y1), (min(bx2, bx1 + 4), chosen_y2), accent, -1)
        cv2.putText(
            canvas,
            label,
            (bx1 + pad_x + 2, text_y),
            font,
            font_scale,
            (250, 250, 252),
            thickness,
            cv2.LINE_AA,
        )

    if status_text is not None and status_rect is not None:
        cv2.rectangle(canvas, (status_rect[0], status_rect[1]), (status_rect[2], status_rect[3]), (20, 20, 24), -1)
        cv2.putText(
            canvas,
            status_text,
            (16, 16 + status_th),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (110, 240, 175),
            1,
            cv2.LINE_AA,
        )

    return canvas
