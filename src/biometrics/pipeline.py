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

import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .estimator import FlagshipEstimator
from .geometry import OneEuroLandmarkFilter, align_face_224, estimate_head_pose
from .models import DEFAULT_MODELS_DIR
from .scrfd import SCRFDDetector
from .tracker import ByteTracker, TargetLocker, TrackDetection
from .types import BoundingBox, TrackedFace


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
        detector: Optional[SCRFDDetector] = None,
        estimator: Optional[FlagshipEstimator] = None,
    ) -> None:
        base_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
        det_be = backend if backend is not None else detector_backend
        est_be = backend if backend is not None else estimator_backend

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
        self.locker = TargetLocker(calibrator=self.estimator.calibrator)
        self._landmark_filters: Dict[int, OneEuroLandmarkFilter] = {}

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
        detections = self.detector.detect(image_bgr)
        if not detections:
            return []

        aligned_crops = [align_face_224(image_bgr, det.landmarks)[0] for det in detections]
        estimates = self.estimator.predict_batch(aligned_crops, flip_tta=flip_tta)

        results: List[TrackedFace] = []
        for idx, (det, est) in enumerate(zip(detections, estimates), start=1):
            pose = det.pose if det.pose is not None else estimate_head_pose(det.landmarks)
            results.append(
                TrackedFace(
                    track_id=idx,
                    bbox=det.bbox,
                    landmarks=det.landmarks,
                    score=det.score,
                    pose=pose,
                    estimate=est,
                    hud_label=est.hud_label(),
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
        SCRFD-10G -> REF_224 alignment -> Flagship V2 (128-D Re-ID) -> ByteTracker ->
        One-Euro landmark smoothing -> TargetLocker range-only temporal stabilization.
        """
        detections = self.detector.detect(frame_bgr)
        if not detections:
            self.tracker.update([])
            self._prune_dead_tracks()
            return []

        now = time.monotonic() if timestamp is None else float(timestamp)
        aligned_crops = [align_face_224(frame_bgr, det.landmarks)[0] for det in detections]
        estimates = self.estimator.predict_batch(aligned_crops, flip_tta=flip_tta)

        track_inputs = [
            TrackDetection(
                bbox=det.bbox.to_xyxy(),
                score=det.score,
                reid_feat=est.reid_embedding,
                landmarks=det.landmarks,
                det_index=i,
            )
            for i, (det, est) in enumerate(zip(detections, estimates))
        ]
        active_tracks = self.tracker.update(track_inputs)
        self._prune_dead_tracks()

        faces: List[TrackedFace] = []
        for trk in active_tracks:
            det_i = trk.last_det_index
            if det_i < 0 or det_i >= len(detections):
                continue
            raw_det = detections[det_i]
            raw_est = estimates[det_i]

            lm_filter = self._landmark_filters.setdefault(trk.track_id, OneEuroLandmarkFilter())
            smooth_lms = lm_filter.filter(raw_det.landmarks, timestamp=now)
            pose = estimate_head_pose(smooth_lms)
            smooth_est, is_locked, frames_obs = self.locker.update(trk.track_id, raw_est)

            x1, y1, x2, y2 = trk.bbox
            faces.append(
                TrackedFace(
                    track_id=trk.track_id,
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, score=trk.score),
                    landmarks=smooth_lms,
                    score=trk.score,
                    pose=pose,
                    estimate=smooth_est,
                    hud_label=smooth_est.hud_label(),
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
        now = time.monotonic() if timestamp is None else float(timestamp)
        with self._lock:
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
                if self._reset_gen == gen:
                    self._latest_faces = faces
                    self._latest_infer_ms = elapsed_ms

    def close(self) -> None:
        self._stop_event.set()
        self._event.set()
        self._worker.join(timeout=5.0)


def draw_range_hud(
    frame_bgr: np.ndarray,
    faces: List[TrackedFace],
    fps: Optional[float] = None,
    infer_ms: Optional[float] = None,
    draw_landmarks: bool = False,
) -> np.ndarray:
    """
    Renders a clean **range-only** visual overlay (`22-34y | Female 99%`) onto a copy of `frame_bgr`.
    Never renders noisy exact single-year point ages on the HUD.
    """
    canvas = frame_bgr.copy()
    img_h, img_w = canvas.shape[:2]
    if img_h == 0 or img_w == 0:
        return canvas

    for face in faces:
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
                cv2.circle(canvas, (int(round(lx)), int(round(ly))), 2, (80, 245, 160), -1, cv2.LINE_AA)

        label = face.hud_label or (face.estimate.hud_label() if face.estimate is not None else f"ID {face.track_id}")
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.56
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        pad_x, pad_y = 7, 5

        bx1 = max(0, min(x1, max(0, img_w - tw - 2 * pad_x)))
        bx2 = min(img_w, bx1 + tw + 2 * pad_x)
        if y1 >= th + 2 * pad_y + 2:
            by1 = y1 - th - 2 * pad_y - 2
            by2 = y1 - 2
        else:
            by1 = min(max(0, y1), max(0, img_h - th - 2 * pad_y))
            by2 = min(img_h, by1 + th + 2 * pad_y)
        text_y = max(by1 + th + pad_y - 1, min(by2 - baseline, by2 - 3))

        # Dark pill background with accent left bar
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (24, 24, 30), -1)
        cv2.rectangle(canvas, (bx1, by1), (min(bx2, bx1 + 4), by2), accent, -1)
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

    if fps is not None:
        status = f"FPS {fps:4.1f}"
        if infer_ms is not None and infer_ms > 0.0:
            status += f" | Infer {infer_ms:5.1f} ms"
        (tw, th), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.rectangle(canvas, (10, 10), (22 + tw, 22 + th), (20, 20, 24), -1)
        cv2.putText(
            canvas,
            status,
            (16, 16 + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (110, 240, 175),
            1,
            cv2.LINE_AA,
        )

    return canvas
