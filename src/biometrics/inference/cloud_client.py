"""
Unified Cloud & Local Hybrid Biometric Client (Camera -> Edge/Cloud -> HUD)
===========================================================================
Captures video stream with automatic multi-backend camera port discovery
(iVCam / USB webcam / DirectShow / MSMF / V4L2), detects faces locally using
multi-scale YuNet, queries Kaggle GPU Server over WebSocket OR falls back seamlessly
to local ConvNeXt-V2 EdgeAsyncPipeline (OpenVINO/CUDA/CPU), updates ByteTrack &
TargetLocker, and renders a real-time HUD.
"""

from __future__ import annotations
import base64
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union, Generator

# Bootstrap native thread env vars via runtime BEFORE importing cv2/numpy/torch
from src.biometrics.runtime import (
    CameraPortScanner,
    ThreadedCameraStream,
    EnvironmentNormalizer,
    HardwareResourceManager,
    suppress_opencv_logs,
)

import cv2
import numpy as np

from src.biometrics.core.geometry import UmeyamaAligner, estimate_head_pose_from_landmarks
from src.biometrics.tracking.byte_tracker import ByteTracker, Detection
from src.biometrics.tracking.target_locker import TargetLocker
from src.biometrics.detection.yunet_detector import YuNetFaceDetector


class CloudInferenceClient:
    """
    Client managing local face detection, WebSocket cloud inference (with automatic
    local ConvNeXt-V2 Edge fallback), ByteTrack ID persistence, and Epistemic Target Locking.
    """

    def __init__(
        self,
        server_url: str = "ws://localhost:8000/ws/infer",
        max_targets: int = 16,
        track_thresh: float = 0.5,
        low_thresh: float = 0.2,
        yunet_model_path: Optional[str | Path] = None,
        target_size: Optional[int] = None,
        enable_local_fallback: bool = False,
        device: str = "auto",
        lock_on_first_shot: Optional[bool] = None,
        min_lock_frames: int = 1,
        interval_hysteresis_margin: float = 0.85,
        backbone_name: str = "auto",
        checkpoint_path: Optional[str | Path] = None,
        reid_refresh_interval: int = 30,
    ):
        HardwareResourceManager.optimize_process_resources()
        self.server_url = server_url
        self.max_targets = int(max_targets)
        if target_size is None:
            self.target_size = 224 if enable_local_fallback else 160
        else:
            self.target_size = int(target_size)
        self.enable_local_fallback = bool(enable_local_fallback)
        self.device = device
        self.backbone_name = str(backbone_name)
        self.checkpoint_path = checkpoint_path
        self.lock_on_first_shot = lock_on_first_shot
        self.min_lock_frames = int(max(1, min_lock_frames))
        self.interval_hysteresis_margin = float(interval_hysteresis_margin)

        self.tracker = ByteTracker(
            track_thresh=track_thresh,
            low_thresh=low_thresh,
            max_targets=self.max_targets,
        )
        self.locker = TargetLocker(
            min_lock_frames=self.min_lock_frames,
            lock_on_first_shot=lock_on_first_shot,
            interval_hysteresis_margin=self.interval_hysteresis_margin,
        )
        self.aligner = UmeyamaAligner(target_size=self.target_size)
        self.env_normalizer = EnvironmentNormalizer()
        self._local_edge: Optional[Any] = None
        self._local_pipeline: Optional[Any] = None
        self.reid_refresh_interval: int = int(reid_refresh_interval)
        self._frame_counter: int = 0
        self._last_infer_frame_by_track: Dict[int, int] = {}

        # Initialize YuNet Face Detector
        if yunet_model_path is None:
            default_p = Path(__file__).resolve().parent.parent.parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
            if default_p.exists():
                yunet_model_path = default_p
            else:
                yunet_model_path = "models/face_detection_yunet_2023mar.onnx"

        self.detector = YuNetFaceDetector(model_path=yunet_model_path, confidence_threshold=0.5)

    def _get_local_edge(self) -> Any:
        if self._local_pipeline is not None and self._local_edge is None:
            self._local_edge = self._local_pipeline
        if self._local_edge is None:
            from src.biometrics.inference.async_pipeline import EdgeAsyncPipeline
            hw_cfg = HardwareResourceManager.resolve_device_and_backend(self.device)
            self._local_edge = EdgeAsyncPipeline(
                backbone_name=self.backbone_name,
                max_targets=self.max_targets,
                use_openvino=hw_cfg["use_openvino"],
                device=self.device,
                checkpoint_path=self.checkpoint_path,
                target_size=self.target_size,
                enable_flip_tta=True,
                lock_on_first_shot=self.locker.lock_on_first_shot,
                min_lock_frames=self.locker.min_lock_frames,
                interval_hysteresis_margin=self.locker.interval_hysteresis_margin,
                reid_refresh_interval=self.reid_refresh_interval,
            )
            self._local_pipeline = self._local_edge
        return self._local_edge

    @staticmethod
    def _box_iou(
        box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float],
    ) -> float:
        xx1 = max(box_a[0], box_b[0])
        yy1 = max(box_a[1], box_b[1])
        xx2 = min(box_a[2], box_b[2])
        yy2 = min(box_a[3], box_b[3])
        inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        return float(inter / (area_a + area_b - inter + 1e-8))

    @staticmethod
    def _boxes_nearby(
        box_a: Tuple[float, float, float, float],
        box_b: Tuple[float, float, float, float],
        margin_ratio: float = 0.25,
    ) -> bool:
        """Returns True if two bounding boxes overlap or lie within `margin_ratio` of their dimensions."""
        wa = max(1.0, float(box_a[2]) - float(box_a[0]))
        ha = max(1.0, float(box_a[3]) - float(box_a[1]))
        wb = max(1.0, float(box_b[2]) - float(box_b[0]))
        hb = max(1.0, float(box_b[3]) - float(box_b[1]))
        ax1 = float(box_a[0]) - margin_ratio * wa
        ay1 = float(box_a[1]) - margin_ratio * ha
        ax2 = float(box_a[2]) + margin_ratio * wa
        ay2 = float(box_a[3]) + margin_ratio * ha
        bx1 = float(box_b[0]) - margin_ratio * wb
        by1 = float(box_b[1]) - margin_ratio * hb
        bx2 = float(box_b[2]) + margin_ratio * wb
        by2 = float(box_b[3]) + margin_ratio * hb
        return (ax1 < bx2) and (ax2 > bx1) and (ay1 < by2) and (ay2 > by1)

    def _match_detections_to_locked_tracks(
        self,
        local_dets: List[Dict[str, Any]],
        iou_thresh: float = 0.25,
        frame_offset: int = 0,
    ) -> Dict[int, Any]:
        """
        Matches each detection in `local_dets` against already-locked active tracks using
        both current and Kalman-predicted bounding boxes. Forces live inference whenever
        another detection, active track, or lost track is nearby, or when periodic Re-ID
        refresh is due, so ByteTrack Re-ID swap defense always receives fresh embeddings.
        """
        if not local_dets or not self.tracker.tracked_tracks:
            return {}

        effective_frame = self._frame_counter + int(frame_offset)
        det_boxes = [ld.get("bbox", (0.0, 0.0, 0.0, 0.0)) for ld in local_dets]
        matched: Dict[int, Any] = {}
        used_track_ids = set()

        for d_idx, d_box in enumerate(det_boxes):
            best_iou = iou_thresh
            best_trk = None
            second_iou = 0.0
            for trk in self.tracker.tracked_tracks:
                pred_box = trk.peek_predicted_bbox() if hasattr(trk, "peek_predicted_bbox") else trk.bbox
                iou = max(self._box_iou(trk.bbox, d_box), self._box_iou(pred_box, d_box))
                if self.locker.is_lock_finalized(trk.track_id) and iou >= best_iou:
                    second_iou = max(second_iou, best_iou if best_trk is not None else 0.0)
                    best_iou = iou
                    best_trk = trk
                else:
                    second_iou = max(second_iou, iou)

            if best_trk is not None and second_iou < 0.20 and best_trk.track_id not in used_track_ids:
                last_inf = self._last_infer_frame_by_track.get(best_trk.track_id, 0)
                if (
                    self.reid_refresh_interval > 0
                    and (effective_frame - last_inf) >= self.reid_refresh_interval
                ):
                    continue

                pred_best = best_trk.peek_predicted_bbox() if hasattr(best_trk, "peek_predicted_bbox") else best_trk.bbox
                nearby_det = any(
                    other_idx != d_idx
                    and (
                        self._boxes_nearby(d_box, other_box)
                        or self._boxes_nearby(best_trk.bbox, other_box)
                        or self._boxes_nearby(pred_best, other_box)
                    )
                    for other_idx, other_box in enumerate(det_boxes)
                )
                if nearby_det:
                    continue

                nearby_other_track = False
                for other_trk in self.tracker.tracked_tracks:
                    if other_trk.track_id == best_trk.track_id:
                        continue
                    other_pred = (
                        other_trk.peek_predicted_bbox()
                        if hasattr(other_trk, "peek_predicted_bbox")
                        else other_trk.bbox
                    )
                    if (
                        self._boxes_nearby(d_box, other_trk.bbox)
                        or self._boxes_nearby(best_trk.bbox, other_trk.bbox)
                        or self._boxes_nearby(d_box, other_pred)
                        or self._boxes_nearby(pred_best, other_pred)
                    ):
                        nearby_other_track = True
                        break
                if nearby_other_track:
                    continue

                nearby_lost_track = False
                for lost_t in self.tracker.lost_tracks:
                    lost_pred = (
                        lost_t.peek_predicted_bbox()
                        if hasattr(lost_t, "peek_predicted_bbox")
                        else lost_t.bbox
                    )
                    if (
                        self._boxes_nearby(d_box, lost_t.bbox)
                        or self._boxes_nearby(best_trk.bbox, lost_t.bbox)
                        or self._boxes_nearby(d_box, lost_pred)
                        or self._boxes_nearby(pred_best, lost_pred)
                    ):
                        nearby_lost_track = True
                        break
                if nearby_lost_track:
                    continue

                matched[d_idx] = best_trk
                used_track_ids.add(best_trk.track_id)

        return matched

    def infer_locally(
        self,
        local_dets: List[Dict[str, Any]],
        frame_offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Runs local ConvNeXt-V2 inference on detected face crops when cloud is offline or disabled.
        If some detections already belong to locked active tracks while a new person enters,
        only infers the newly entering unlocked crop(s) and passes reid_embedding=None for isolated skipped tracks.
        """
        if not local_dets:
            return []
        edge = self._get_local_edge()
        locked_map = self._match_detections_to_locked_tracks(local_dets, frame_offset=frame_offset)
        skip_locked = len(locked_map) > 0

        crops_rgb: List[np.ndarray] = []
        env_mults: List[float] = []
        infer_det_indices: List[int] = []
        for idx, ld in enumerate(local_dets):
            if skip_locked and (idx in locked_map or float(ld.get("score", 0.9)) < self.tracker.track_thresh):
                continue
            crop_bgr = ld.get("crop")
            if crop_bgr is not None:
                crop_rgb_raw = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                norm_rgb, env_info = self.env_normalizer.normalize_crop_for_inference(crop_rgb_raw, is_bgr=False)
                crops_rgb.append(norm_rgb)
                env_mults.append(float(env_info.get("uncertainty_multiplier", 1.0)))
                infer_det_indices.append(idx)

        inferred_by_idx: Dict[int, Dict[str, Any]] = {}
        if crops_rgb:
            if hasattr(edge, "_infer_crops"):
                ages, stds, g_logits, reids = edge._infer_crops(crops_rgb)
                a_interval_probs = getattr(edge, "_last_interval_probs", None)
            elif hasattr(edge, "model") and hasattr(edge.model, "predict_smooth"):
                import torch

                batch_arr = np.stack(crops_rgb, axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1.0
                batch_tensor = torch.from_numpy(np.ascontiguousarray(batch_arr))
                pred_out = edge.model.predict_smooth(batch_tensor)
                if isinstance(pred_out, (tuple, list)) and len(pred_out) >= 4:
                    g_probs, a_preds, a_stds, a_interval_probs = pred_out[0], pred_out[1], pred_out[2], pred_out[3]
                    g_np = g_probs.detach().cpu().numpy() if hasattr(g_probs, "detach") else np.asarray(g_probs)
                    g_clip = np.clip(g_np.reshape(-1), 1e-5, 1.0 - 1e-5)
                    g_logits = np.log(g_clip / (1.0 - g_clip)).tolist()
                    ages = (a_preds.detach().cpu().numpy() if hasattr(a_preds, "detach") else np.asarray(a_preds)).reshape(-1).tolist()
                    stds = (a_stds.detach().cpu().numpy() if hasattr(a_stds, "detach") else np.asarray(a_stds)).reshape(-1).tolist()
                    iv_np = a_interval_probs.detach().cpu().numpy() if hasattr(a_interval_probs, "detach") else np.asarray(a_interval_probs)
                    a_interval_probs = [iv_np[k] for k in range(len(ages))]
                    reids = [None] * len(ages)
                else:
                    ages = pred_out["expected_age"].detach().cpu().numpy().reshape(-1).tolist()
                    stds = pred_out.get("total_std", pred_out["aleatoric_std"]).detach().cpu().numpy().reshape(-1).tolist()
                    g_logits = pred_out["gender_logit"].detach().cpu().numpy().reshape(-1).tolist()
                    iv_np = pred_out["age_interval_probs"].detach().cpu().numpy()
                    a_interval_probs = [iv_np[k] for k in range(len(ages))]
                    reid_np = pred_out["reid_embedding"].detach().cpu().numpy()
                    reids = [reid_np[k] for k in range(len(ages))]
            else:
                ages, stds, g_logits, reids, a_interval_probs = [], [], [], [], None

            for i, det_idx in enumerate(infer_det_indices):
                if i >= len(ages):
                    break
                g_logit = float(g_logits[i])
                g_prob = float(1.0 / (1.0 + np.exp(-np.clip(g_logit, -20.0, 20.0))))
                iv_prob_i = None
                if isinstance(a_interval_probs, (list, tuple, np.ndarray)) and i < len(a_interval_probs):
                    if a_interval_probs[i] is not None:
                        iv_prob_i = np.asarray(a_interval_probs[i], dtype=np.float32).tolist()
                inferred_by_idx[det_idx] = {
                    "expected_age": float(ages[i]),
                    "aleatoric_std": float(stds[i]),
                    "gender_logit": g_logit,
                    "gender_prob": g_prob,
                    "age_interval_probs": iv_prob_i,
                    "reid_embedding": reids[i].tolist() if reids[i] is not None else None,
                }

        if not skip_locked and len(inferred_by_idx) == len(local_dets):
            return [inferred_by_idx[idx] for idx in range(len(local_dets))]

        results: List[Dict[str, Any]] = []
        for idx in range(len(local_dets)):
            if idx in inferred_by_idx:
                results.append(inferred_by_idx[idx])
            elif idx in locked_map:
                # Never copy stale track.reid_feat onto skipped detections: pass None so
                # ByteTrack Re-ID swap defense is never blinded by synthetic cosine_dist=0.
                results.append({
                    "reid_embedding": None,
                    "is_cached_lock": True,
                })
            else:
                results.append({"is_cached_lock": True})
        return results

    def detect_faces(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detects faces in frame using YuNet and extracts aligned crops (224x224 or 160x160).
        
        Args:
            frame: (H, W, 3) BGR image
        Returns:
            List of detection dicts with 'bbox', 'score', 'crop', and optional 'landmarks'
        """
        if frame is None or frame.size == 0 or frame.ndim != 3:
            return []
        H, W = frame.shape[:2]
        if H < 20 or W < 20:
            return []

        raw_dets = self.detector.detect(frame)
        results = []
        for d in raw_dets:
            x1 = max(0, int(d.bbox.x))
            y1 = max(0, int(d.bbox.y))
            x2 = min(W, int(d.bbox.x + d.bbox.width))
            y2 = min(H, int(d.bbox.y + d.bbox.height))
            if x2 > x1 and y2 > y1:
                crop_aligned = None
                valid_lmks: Optional[np.ndarray] = None
                lmks_obj = getattr(d, "landmarks", None)
                if lmks_obj is not None:
                    try:
                        lmks_pts = lmks_obj.points if hasattr(lmks_obj, "points") else np.asarray(lmks_obj, dtype=np.float32)
                        if lmks_pts.shape == (5, 2) and np.all(np.isfinite(lmks_pts)):
                            valid_lmks = np.asarray(lmks_pts, dtype=np.float32)
                            crop_aligned = self.aligner.align(frame, valid_lmks)
                    except Exception:
                        crop_aligned = None
                if crop_aligned is None:
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0:
                        crop_aligned = cv2.resize(crop, (self.target_size, self.target_size))
                if crop_aligned is not None:
                    det_dict: Dict[str, Any] = {
                        "bbox": (float(x1), float(y1), float(x2), float(y2)),
                        "score": float(d.bbox.confidence),
                        "crop": crop_aligned,
                    }
                    if valid_lmks is not None:
                        det_dict["landmarks"] = valid_lmks
                    results.append(det_dict)
        return results

    def encode_crops(self, local_dets: List[Dict[str, Any]]) -> List[str]:
        """Encodes face crops as JPEG base64 strings for compact WebSocket transport."""
        crops_b64 = []
        for ld in local_dets:
            crop = ld.get("crop")
            if crop is not None:
                _, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                crops_b64.append(base64.b64encode(enc.tobytes()).decode("utf-8"))
        return crops_b64

    def _all_detections_match_locked_tracks(
        self,
        local_dets: List[Dict[str, Any]],
        iou_thresh: float = 0.25,
        frame_offset: int = 0,
    ) -> bool:
        """
        Returns True if every high-confidence detection in `local_dets` unambiguously matches
        a distinct active track that already has a locked first-shot biometric measurement.
        """
        if not local_dets:
            return True
        matched = self._match_detections_to_locked_tracks(
            local_dets, iou_thresh=iou_thresh, frame_offset=frame_offset
        )
        for idx, ld in enumerate(local_dets):
            if float(ld.get("score", 0.9)) < self.tracker.track_thresh:
                continue
            if idx not in matched:
                return False
        return True

    def update_local_tracks(
        self,
        local_dets: List[Dict[str, Any]],
        cloud_results: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Associates cloud/local predictions with local detections and updates tracker & locker.
        Guarantees that the first target lock is immediately measured and subsequent frames stay rock-solid.
        """
        self._frame_counter += 1
        if (
            cloud_results is None
            and self.enable_local_fallback
            and local_dets
            and not self._all_detections_match_locked_tracks(local_dets)
            and any(ld.get("crop") is not None for ld in local_dets)
        ):
            cloud_results = self.infer_locally(local_dets)

        tracker_dets: List[Detection] = []
        for i, ld in enumerate(local_dets):
            bbox = ld.get("bbox", (0.0, 0.0, 0.0, 0.0))
            score = float(ld.get("score", 0.9))
            reid_feat = None
            if cloud_results and i < len(cloud_results):
                reid_raw = cloud_results[i].get("reid_embedding")
                if reid_raw is not None:
                    reid_feat = np.array(reid_raw, dtype=np.float32)
            # Never copy stale track.reid_feat onto skipped detections: pass reid_feat=None on
            # isolated skipped frames so ByteTrack Re-ID swap defense is never blinded.
            tracker_dets.append(Detection(bbox=bbox, score=score, reid_feat=reid_feat, det_id=i))

        online_tracks = self.tracker.update(tracker_dets)
        retain_ids = [t.track_id for t in online_tracks] + [t.track_id for t in self.tracker.lost_tracks]
        self.locker.prune_inactive(retain_ids)
        retain_set = set(retain_ids)
        for stale_tid in [tid for tid in self._last_infer_frame_by_track if tid not in retain_set]:
            self._last_infer_frame_by_track.pop(stale_tid, None)
        for lost_t in self.tracker.lost_tracks:
            self.locker.coast(lost_t.track_id)

        used_det_indices = set()
        output_targets: List[Dict[str, Any]] = []
        for t in online_tracks:
            matched_res = None
            matched_det_idx: Optional[int] = None
            if cloud_results and len(cloud_results) > 0:
                if t.last_det_id is not None:
                    matched_det_idx = t.last_det_id
                    if t.last_det_id < len(cloud_results):
                        matched_res = cloud_results[t.last_det_id]
                        used_det_indices.add(t.last_det_id)
                else:
                    # Strict 1-to-1 Spatial IoU fallback ONLY when tracker did not link a specific det_id
                    best_iou = 0.2
                    best_idx = None
                    for idx, ld in enumerate(local_dets):
                        if idx in used_det_indices:
                            continue
                        b = ld.get("bbox", (0.0, 0.0, 0.0, 0.0))
                        iou = self._box_iou(t.bbox, b)
                        if iou > best_iou:
                            best_iou = iou
                            best_idx = idx
                    if best_idx is not None and best_idx < len(cloud_results):
                        matched_res = cloud_results[best_idx]
                        matched_det_idx = best_idx
                        used_det_indices.add(best_idx)

            iv_probs_pred = None
            if matched_res is not None and not matched_res.get("is_cached_lock", False) and "expected_age" in matched_res:
                age_pred = float(matched_res.get("expected_age", 25.0))
                std_pred = float(matched_res.get("aleatoric_std", 1.0))
                g_logit = float(matched_res.get("gender_logit", 0.0))
                raw_iv = matched_res.get("age_interval_probs")
                if raw_iv is not None:
                    iv_probs_pred = np.asarray(raw_iv, dtype=np.float32)
                has_meas = True
                self._last_infer_frame_by_track[t.track_id] = self._frame_counter
            else:
                age_pred = 25.0
                existing_kf = self.locker.age_filters.get(t.track_id)
                if existing_kf is not None and t.track_id in self.locker._measured_tracks:
                    std_pred = float(np.sqrt(max(0.25, existing_kf.var)))
                else:
                    std_pred = 1.0
                g_logit = 0.0
                has_meas = False

            yaw_val, pitch_val = 0.0, 0.0
            det_i_for_pose = (
                t.last_det_id
                if (t.last_det_id is not None and 0 <= t.last_det_id < len(local_dets))
                else matched_det_idx
            )
            if det_i_for_pose is not None and 0 <= det_i_for_pose < len(local_dets):
                lmks_pose = local_dets[det_i_for_pose].get("landmarks")
                if lmks_pose is not None:
                    yaw_val, pitch_val = estimate_head_pose_from_landmarks(lmks_pose)

            lock_info = self.locker.update(
                track_id=t.track_id,
                age_pred=age_pred,
                aleatoric_std=std_pred,
                gender_logit=g_logit,
                yaw=yaw_val,
                pitch=pitch_val,
                age_interval_probs=iv_probs_pred,
                has_measurement=has_meas,
            )

            output_targets.append({
                "track_id": t.track_id,
                "bbox": t.bbox,
                "score": t.score,
                "locked_age": lock_info["locked_age"],
                "locked_age_interval": lock_info["locked_age_interval"],
                "locked_age_interval_idx": lock_info["locked_age_interval_idx"],
                "locked_gender": lock_info["locked_gender"],
                "gender_prob": lock_info["gender_prob"],
                "aleatoric_std": std_pred,
            })

        return output_targets

    def query_cloud(
        self,
        local_dets: List[Dict[str, Any]],
        ws_conn: Any = None,
    ) -> Tuple[Optional[List[Dict[str, Any]]], float]:
        """
        Transmits encoded face crops to Kaggle cloud server and receives biometric predictions.
        """
        if not local_dets:
            return [], 0.0

        crops_b64 = self.encode_crops(local_dets)
        if not crops_b64:
            return [], 0.0

        t0 = time.perf_counter()

        # 1. Active WebSocket persistent connection
        if ws_conn is not None:
            try:
                payload = json.dumps({
                    "request_id": f"req_{int(time.time() * 1000)}",
                    "crops": crops_b64,
                })
                ws_conn.send(payload)
                resp_raw = ws_conn.recv(timeout=1.0)
                resp = json.loads(resp_raw)
                lat = (time.perf_counter() - t0) * 1000.0
                return resp.get("results", []), lat
            except Exception:
                pass

        # 2. REST HTTP fallback if server_url is http/https
        if self.server_url.startswith("http://") or self.server_url.startswith("https://"):
            try:
                import requests
                resp = requests.post(
                    f"{self.server_url.rstrip('/')}/infer",
                    json={
                        "request_id": f"req_{int(time.time() * 1000)}",
                        "crops_base64": crops_b64,
                    },
                    timeout=1.0,
                )
                lat = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    return resp.json().get("results", []), lat
            except Exception:
                pass

        return None, 0.0

    def render_hud(
        self,
        frame: np.ndarray,
        targets: List[Dict[str, Any]],
        fps: float = 0.0,
        latency_ms: float = 0.0,
        cloud_connected: bool = True,
        mode_label: Optional[str] = None,
        show_telemetry: bool = False,
    ) -> np.ndarray:
        """Renders clean HUD overlay displaying ONLY Gender and Age Range on locked target boxes."""
        hud_img = frame.copy()
        img_h, img_w = hud_img.shape[:2]

        if show_telemetry:
            status_str = mode_label or ("ONLINE" if cloud_connected else "COASTING")
            header_text = f"FPS: {fps:4.1f} | Infer: {latency_ms:4.1f}ms | Targets: {len(targets)} | Mode: {status_str}"
            (hw, _), _ = cv2.getTextSize(header_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(hud_img, (10, 10), (max(320, hw + 26), 34), (20, 20, 20), -1)
            stat_color = (0, 255, 120) if cloud_connected else (0, 180, 255)
            cv2.putText(hud_img, header_text, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, stat_color, 1, cv2.LINE_AA)

        for tgt in targets:
            x1, y1, x2, y2 = [int(v) for v in tgt["bbox"]]
            age = tgt["locked_age"]
            gender = tgt["locked_gender"]

            color = (200, 50, 220) if gender == "Female" else (240, 180, 40)

            cv2.rectangle(hud_img, (x1, y1), (x2, y2), color, 2)
            corner_len = min(15, max(5, (x2 - x1) // 4))
            cv2.line(hud_img, (x1, y1), (x1 + corner_len, y1), color, 3)
            cv2.line(hud_img, (x1, y1), (x1, y1 + corner_len), color, 3)
            cv2.line(hud_img, (x2, y1), (x2 - corner_len, y1), color, 3)
            cv2.line(hud_img, (x2, y1), (x2, y1 + corner_len), color, 3)

            from ..estimation.intervals import get_fine_interval_for_age
            age_iv = tgt.get("locked_age_interval") or get_fine_interval_for_age(age)[0]
            label = f"{gender} | {age_iv}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            bx1 = max(0, min(x1, max(0, img_w - tw - 10)))
            bx2 = min(img_w, bx1 + tw + 10)
            if y1 >= th + 10:
                by1 = y1 - th - 10
                by2 = y1
                text_y = y1 - 5
            else:
                by1 = max(0, y1)
                by2 = min(img_h, by1 + th + 10)
                text_y = min(img_h - 4, by1 + th + 4)

            cv2.rectangle(hud_img, (bx1, by1), (bx2, by2), color, -1)
            cv2.putText(
                hud_img,
                label,
                (bx1 + 5, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return hud_img

    def open_camera(self, camera_source: Union[int, str] = "auto") -> cv2.VideoCapture:
        """
        Opens camera capture stream with automatic multi-backend port discovery & failover
        across Windows (DirectShow/MSMF), macOS (AVFoundation), and Linux (V4L2).
        """
        with suppress_opencv_logs():
            if isinstance(camera_source, str) and camera_source.strip().lower() in ("auto", "scan", "default", ""):
                best = CameraPortScanner.find_best_camera_port("auto")
                if best.is_opened and isinstance(best.port, int):
                    cap = cv2.VideoCapture(best.port, best.backend_id) if best.backend_id != 0 else cv2.VideoCapture(best.port)
                else:
                    cap = None
                    for _, backend_id in CameraPortScanner.get_platform_backends():
                        cap = cv2.VideoCapture(0, backend_id) if backend_id != 0 else cv2.VideoCapture(0)
                        if cap is not None and cap.isOpened():
                            break
                    if cap is None:
                        cap = cv2.VideoCapture(0)
            elif isinstance(camera_source, int):
                cap = None
                for _, backend_id in CameraPortScanner.get_platform_backends():
                    cap = cv2.VideoCapture(camera_source, backend_id) if backend_id != 0 else cv2.VideoCapture(camera_source)
                    if cap is not None and cap.isOpened():
                        break
                if cap is None or not cap.isOpened():
                    best = CameraPortScanner.find_best_camera_port("auto")
                    if best.is_opened and isinstance(best.port, int):
                        cap = cv2.VideoCapture(best.port, best.backend_id) if best.backend_id != 0 else cv2.VideoCapture(best.port)
                    elif cap is None:
                        cap = cv2.VideoCapture(camera_source)
            else:
                cap = cv2.VideoCapture(str(camera_source))

            if cap is not None and cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FPS, 60)
                except Exception:
                    pass
            return cap

    def run_live_stream(
        self,
        camera_source: Union[int, str] = "auto",
        max_frames: Optional[int] = None,
        display: bool = False,
        use_cloud: bool = True,
        allow_demo_fallback: bool = False,
        infer_interval: int = 2,
        pre_scanned_info: Optional[Any] = None,
    ) -> Generator[np.ndarray, None, None]:
        """
        Live video processing generator with zero-lag threaded camera capture,
        automatic port discovery, cloud WebSocket tunnel, and local EdgeAsyncPipeline fallback.
        Locks targets on first acquisition and skips redundant re-inference once locked.
        """
        if self.enable_local_fallback and not use_cloud:
            self._get_local_edge()

        stream = ThreadedCameraStream(
            camera_source=camera_source,
            use_threading=True,
            allow_demo_fallback=allow_demo_fallback,
            pre_scanned_info=pre_scanned_info,
        )
        frame_count = 0

        ws_conn = None
        if use_cloud and (self.server_url.startswith("ws://") or self.server_url.startswith("wss://")):
            try:
                from websockets.sync.client import connect
                ws_conn = connect(self.server_url, open_timeout=1.5)
            except Exception:
                ws_conn = None
            if ws_conn is None and self.enable_local_fallback:
                self._get_local_edge()

        fps = 0.0
        rtt_lat = 0.0
        has_local_edge_active = self._local_edge is not None
        win_name = "Biometric Target Locker HUD [ConvNeXt-V2]"

        try:
            while stream.isOpened():
                t_start = time.perf_counter()
                ret, frame = stream.read()
                if not ret or frame is None:
                    break

                frame_count += 1
                local_dets = self.detect_faces(frame)

                cloud_res = None
                mode_label = "COASTING"
                if use_cloud and local_dets and not self._all_detections_match_locked_tracks(local_dets, frame_offset=1):
                    cloud_res, rtt_lat = self.query_cloud(local_dets, ws_conn=ws_conn)
                    if cloud_res is not None:
                        mode_label = "CLOUD-GPU"

                # Automatic local Edge inference ONLY for newly appearing/unlocked/approaching/refresh-due targets
                if cloud_res is None and self.enable_local_fallback and local_dets:
                    if not self._all_detections_match_locked_tracks(local_dets, frame_offset=1):
                        t_inf = time.perf_counter()
                        cloud_res = self.infer_locally(local_dets, frame_offset=1)
                        rtt_lat = (time.perf_counter() - t_inf) * 1000.0
                        has_local_edge_active = True
                    else:
                        cloud_res = None
                    mode_label = f"LOCAL-EDGE (Port {stream.port_info.port})"

                targets = self.update_local_tracks(local_dets=local_dets, cloud_results=cloud_res)

                dt = time.perf_counter() - t_start
                if dt > 0:
                    inst_fps = 1.0 / dt
                    fps = 0.9 * fps + 0.1 * inst_fps if fps > 0 else inst_fps

                hud_frame = self.render_hud(
                    frame,
                    targets,
                    fps=fps,
                    latency_ms=rtt_lat,
                    cloud_connected=(cloud_res is not None or has_local_edge_active or not use_cloud),
                    mode_label=mode_label,
                )

                if display:
                    cv2.imshow(win_name, hud_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        break
                    if key in (ord("r"), ord("R")):
                        self.locker.reset()
                    if key in (ord("c"), ord("C")):
                        new_p = stream.switch_to_next_port()
                        self.locker.reset()
                        print(f"🔄 Switched camera port -> {new_p.port} [{new_p.backend_name}] ({new_p.device_name})")
                    try:
                        if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except Exception:
                        pass

                yield hud_frame

                if max_frames is not None and frame_count >= max_frames:
                    break
        finally:
            stream.release()
            if ws_conn is not None:
                try:
                    ws_conn.close()
                except Exception:
                    pass
            if display:
                cv2.destroyAllWindows()

