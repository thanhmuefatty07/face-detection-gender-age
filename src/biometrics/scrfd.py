"""
Hardened InsightFace SCRFD-10G (`det_10g.onnx`) Native Face Detector
====================================================================
Runs natively on ONNX Runtime (CUDA / CoreML / CPU) or OpenVINO CPU (`f32`)
with ZERO `insightface` or PyTorch dependency:
  - Fixed 640x640 aspect-preserving top-left letterbox (zero 16:9 warp distortion,
    exact inverse bbox & 5-point mapping, zero ORT `VerifyOutputSizes` warnings).
  - Shape-keyed 9-head decoder across strides (8, 16, 32) with precomputed anchor grids.
  - Pure vectorized NumPy IoU NMS.
  - Geometric landmark sanity checks (eye order, mouth order, mouth below eyes,
    `min_face_px=48`) and strict fail-closed `[]` return (ZERO ghost-face fabrication).
  - SHA-256 verification on load via `src.biometrics.models`.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .geometry import estimate_head_pose, normalize_bgr_uint8
from .models import (
    MODEL_REGISTRY,
    compute_sha256,
    prepare_safe_ov_cache_dir,
    resolve_verified_model,
)
from .types import BoundingBox, FaceDetection

SCRFD_INPUT_SIZE: int = 640
SCRFD_STRIDES: Tuple[int, int, int] = (8, 16, 32)
SCRFD_NUM_ANCHORS: int = 2


def letterbox_640(
    image_bgr: np.ndarray,
    input_size: int = SCRFD_INPUT_SIZE,
) -> Tuple[np.ndarray, float, int, int]:
    """
    Resizes `image_bgr` preserving aspect ratio to fit within `(input_size, input_size)`
    and right/bottom zero-pads into a fixed square canvas at top-left origin `(0, 0)`.

    Returns:
        (canvas_bgr_u8, scale, orig_w, orig_h)
    """
    orig_h, orig_w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    scale = min(float(input_size) / float(orig_w), float(input_size) / float(orig_h))
    new_w = max(1, min(input_size, int(round(orig_w * scale))))
    new_h = max(1, min(input_size, int(round(orig_h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    return canvas, scale, orig_w, orig_h


def preprocess_scrfd_blob(canvas_bgr: np.ndarray) -> np.ndarray:
    """Converts a 640x640 BGR uint8 canvas into contiguous RGB float32 NCHW `(x - 127.5) / 128.0`."""
    rgb = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)
    blob = (rgb.astype(np.float32) - 127.5) * (1.0 / 128.0)
    return np.ascontiguousarray(blob.transpose(2, 0, 1)[None, :, :, :], dtype=np.float32)


def vectorized_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.40,
) -> np.ndarray:
    """Pure vectorized NumPy greedy IoU Non-Maximum Suppression returning kept indices."""
    if boxes.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]

    kept: List[int] = []
    while order.size > 0:
        best = int(order[0])
        kept.append(best)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[best], x1[rest])
        yy1 = np.maximum(y1[best], y1[rest])
        xx2 = np.minimum(x2[best], x2[rest])
        yy2 = np.minimum(y2[best], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[best] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / (union + 1e-6), 0.0)
        order = rest[iou <= iou_threshold]

    return np.asarray(kept, dtype=np.int64)


def _is_geometrically_sane(
    bbox_xyxy: Tuple[float, float, float, float],
    kps: np.ndarray,
    min_face_px: int,
) -> bool:
    """Rejects degenerate boxes, tiny faces (< min_face_px), and inverted/impossible landmarks."""
    x1, y1, x2, y2 = bbox_xyxy
    bw = x2 - x1
    bh = y2 - y1
    if not (np.isfinite(bw) and np.isfinite(bh) and bw >= float(min_face_px) and bh >= float(min_face_px)):
        return False
    if kps.shape != (5, 2) or not np.all(np.isfinite(kps)):
        return False

    # Left eye left of right eye; left mouth corner left of right mouth corner
    if kps[0, 0] >= kps[1, 0] or kps[3, 0] >= kps[4, 0]:
        return False

    # Eyes above mouth (upright orientation sanity)
    eye_mid_y = 0.5 * (float(kps[0, 1]) + float(kps[1, 1]))
    mouth_mid_y = 0.5 * (float(kps[3, 1]) + float(kps[4, 1]))
    if mouth_mid_y <= eye_mid_y:
        return False

    # Non-collapsed inter-ocular and eye-to-mouth geometry
    iod = float(np.linalg.norm(kps[1] - kps[0]))
    emd = float(np.linalg.norm(0.5 * (kps[3] + kps[4]) - 0.5 * (kps[0] + kps[1])))
    if iod < max(6.0, 0.12 * bw) or emd < max(6.0, 0.12 * bh):
        return False

    return True


def _build_anchor_centers(input_size: int = SCRFD_INPUT_SIZE) -> Dict[int, np.ndarray]:
    """Precomputes SCRFD anchor center grids keyed by anchor count per FPN stride."""
    grids: Dict[int, np.ndarray] = {}
    for stride in SCRFD_STRIDES:
        fh = input_size // stride
        fw = input_size // stride
        yv, xv = np.meshgrid(np.arange(fh, dtype=np.float32), np.arange(fw, dtype=np.float32), indexing="ij")
        centers = np.stack([xv, yv], axis=-1).reshape(-1, 2) * float(stride)
        if SCRFD_NUM_ANCHORS > 1:
            centers = np.repeat(centers, SCRFD_NUM_ANCHORS, axis=0)
        grids[stride] = np.ascontiguousarray(centers, dtype=np.float32)
    return grids


def decode_scrfd_outputs(
    outputs: Sequence[np.ndarray],
    scale: float,
    orig_w: int,
    orig_h: int,
    anchor_centers: Dict[int, np.ndarray],
    conf_threshold: float = 0.50,
    nms_threshold: float = 0.40,
    min_face_px: int = 48,
    max_faces: Optional[int] = None,
) -> List[FaceDetection]:
    """
    Shape-keyed 9-head SCRFD decoder. Matches output tensors purely by `(anchor_count, trailing_dim)`
    rather than brittle list indices, applies vectorized thresholding & NMS, maps coordinates
    inversely from the 640x640 letterbox back to `(orig_w, orig_h)`, and enforces geometric sanity.
    """
    count_to_stride: Dict[int, int] = {grid.shape[0]: stride for stride, grid in anchor_centers.items()}
    grouped: Dict[int, Dict[int, np.ndarray]] = {s: {} for s in SCRFD_STRIDES}

    for raw in outputs:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            continue
        n_anchors, c_dim = int(arr.shape[0]), int(arr.shape[1])
        stride = count_to_stride.get(n_anchors)
        if stride is not None and c_dim in (1, 4, 10):
            grouped[stride][c_dim] = arr

    inv_scale = 1.0 / max(float(scale), 1e-8)
    all_boxes: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    all_kps: List[np.ndarray] = []

    for stride in SCRFD_STRIDES:
        heads = grouped[stride]
        if 1 not in heads or 4 not in heads or 10 not in heads:
            continue

        scores = heads[1].reshape(-1)
        keep_mask = np.isfinite(scores) & (scores >= float(conf_threshold))
        if not np.any(keep_mask):
            continue

        centers = anchor_centers[stride][keep_mask]  # (K, 2)
        pos_scores = scores[keep_mask]  # (K,)
        bbox_d = heads[4][keep_mask] * float(stride)  # (K, 4) -> l, t, r, b
        kps_d = heads[10][keep_mask] * float(stride)  # (K, 10) -> 5x(dx, dy)

        finite_geom = np.all(np.isfinite(bbox_d), axis=1) & np.all(np.isfinite(kps_d), axis=1)
        if not np.all(finite_geom):
            centers = centers[finite_geom]
            pos_scores = pos_scores[finite_geom]
            bbox_d = bbox_d[finite_geom]
            kps_d = kps_d[finite_geom]
            if pos_scores.size == 0:
                continue

        x1 = np.clip((centers[:, 0] - bbox_d[:, 0]) * inv_scale, 0.0, float(orig_w))
        y1 = np.clip((centers[:, 1] - bbox_d[:, 1]) * inv_scale, 0.0, float(orig_h))
        x2 = np.clip((centers[:, 0] + bbox_d[:, 2]) * inv_scale, 0.0, float(orig_w))
        y2 = np.clip((centers[:, 1] + bbox_d[:, 3]) * inv_scale, 0.0, float(orig_h))

        # Soft-clamp keypoints to expanded bbox margin (+/- 0.35 * max(bw, bh)) so edge faces
        # retain undistorted similarity geometry while extreme outlier predictions stay bounded.
        bw = np.maximum(1.0, x2 - x1)
        bh = np.maximum(1.0, y2 - y1)
        margin = 0.35 * np.maximum(bw, bh)
        kp_x_lo = (x1 - margin)[:, None]
        kp_x_hi = (x2 + margin)[:, None]
        kp_y_lo = (y1 - margin)[:, None]
        kp_y_hi = (y2 + margin)[:, None]

        kps_xy = (kps_d.reshape(-1, 5, 2) + centers[:, None, :]) * inv_scale
        kps_xy[:, :, 0] = np.clip(kps_xy[:, :, 0], kp_x_lo, kp_x_hi)
        kps_xy[:, :, 1] = np.clip(kps_xy[:, :, 1], kp_y_lo, kp_y_hi)

        all_boxes.append(np.stack([x1, y1, x2, y2], axis=-1))
        all_scores.append(pos_scores)
        all_kps.append(kps_xy)

    if not all_boxes:
        return []

    boxes_cat = np.concatenate(all_boxes, axis=0)
    scores_cat = np.concatenate(all_scores, axis=0)
    kps_cat = np.concatenate(all_kps, axis=0)

    kept_idx = vectorized_nms(boxes_cat, scores_cat, iou_threshold=float(nms_threshold))
    detections: List[FaceDetection] = []
    for idx in kept_idx:
        bx1, by1, bx2, by2 = (
            float(boxes_cat[idx, 0]),
            float(boxes_cat[idx, 1]),
            float(boxes_cat[idx, 2]),
            float(boxes_cat[idx, 3]),
        )
        kps_i = kps_cat[idx].astype(np.float32)
        if not _is_geometrically_sane((bx1, by1, bx2, by2), kps_i, min_face_px=min_face_px):
            continue
        score_i = float(scores_cat[idx])
        detections.append(
            FaceDetection(
                bbox=BoundingBox(x1=bx1, y1=by1, x2=bx2, y2=by2, score=score_i),
                landmarks=kps_i,
                score=score_i,
                pose=estimate_head_pose(kps_i),
            )
        )
        if max_faces is not None and len(detections) >= int(max_faces):
            break

    return detections


class SCRFDDetector:
    """
    Production SCRFD-10G (`scrfd_10g.onnx`) detector supporting ONNX Runtime and OpenVINO CPU `f32`.
    Verifies cryptographic SHA-256 digest on load and fails closed (`[]`) on zero detections.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        models_dir: Optional[str | Path] = None,
        backend: str = "auto",
        conf_threshold: float = 0.50,
        nms_threshold: float = 0.40,
        min_face_px: int = 48,
        num_threads: Optional[int] = None,
        verify_sha256: bool = True,
    ) -> None:
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold)
        self.min_face_px = int(max(1, min_face_px))
        self.input_size = SCRFD_INPUT_SIZE
        self._anchor_centers = _build_anchor_centers(self.input_size)
        self._infer_lock = threading.Lock()

        self.model_path: Path = resolve_verified_model(
            "scrfd_10g",
            model_path=model_path,
            models_dir=models_dir,
            verify_sha256=verify_sha256,
        )
        self._model_sha256: str = (
            MODEL_REGISTRY["scrfd_10g"].sha256
            if verify_sha256
            else compute_sha256(self.model_path)
        )
        self._num_threads: int = int(num_threads) if num_threads is not None else min(4, max(1, os.cpu_count() or 4))

        self.backend_name: str = ""
        self._ort_session = None
        self._ort_input_name: str = ""
        self._ov_compiled = None
        self._ov_request = None

        self._init_backend(str(backend).strip().lower())

    def _init_backend(self, requested: str) -> None:
        if requested not in ("auto", "onnxruntime", "openvino"):
            raise ValueError(f"Unsupported backend {requested!r}; expected 'auto', 'onnxruntime', or 'openvino'.")

        if requested == "openvino":
            self._init_openvino()
            return
        if requested == "onnxruntime":
            self._init_onnxruntime()
            return

        # Auto: prefer GPU ORT (CUDA / CoreML), otherwise OpenVINO CPU f32 (fallback ORT CPU)
        if self._has_ort_gpu_provider():
            self._init_onnxruntime()
            return
        try:
            self._init_openvino()
        except Exception:
            self._init_onnxruntime()

    @staticmethod
    def _has_ort_gpu_provider() -> bool:
        try:
            import onnxruntime as ort

            avail = set(ort.get_available_providers())
            return bool(avail & {"CUDAExecutionProvider", "CoreMLExecutionProvider"})
        except Exception:
            return False

    def _init_onnxruntime(self) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = [
            p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider") if p in avail
        ]
        if not providers:
            providers = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self._num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.log_severity_level = 3

        self._ort_session = ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=providers)
        self._ort_input_name = self._ort_session.get_inputs()[0].name
        active = self._ort_session.get_providers()[0]
        self.backend_name = f"onnxruntime:{active}"

    def _init_openvino(self) -> None:
        import openvino as ov

        core = ov.Core()
        ov_ver = getattr(ov, "__version__", "unknown")
        cache_key = hashlib.blake2b(
            f"scrfd_10g|{self._model_sha256}|f32|{ov_ver}|{self.input_size}".encode("utf-8"),
            digest_size=8,
        ).hexdigest()
        cache_dir = prepare_safe_ov_cache_dir(self.model_path.parent, f"scrfd_{cache_key}")
        if cache_dir is not None:
            core.set_property({"CACHE_DIR": str(cache_dir)})

        ov_model = core.read_model(str(self.model_path))
        ov_model.reshape([1, 3, self.input_size, self.input_size])
        compile_props = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": "f32",
            "INFERENCE_NUM_THREADS": self._num_threads,
        }
        self._ov_compiled = core.compile_model(ov_model, "CPU", compile_props)
        del ov_model
        self._ov_request = self._ov_compiled.create_infer_request()
        self.backend_name = "openvino:CPU:f32"

    def _run_raw(self, blob: np.ndarray) -> List[np.ndarray]:
        with self._infer_lock:
            if self._ov_request is not None:
                res = self._ov_request.infer([blob])
                return [np.array(v, dtype=np.float32, copy=True) for v in res.values()]
            if self._ort_session is not None:
                outs = self._ort_session.run(None, {self._ort_input_name: blob})
                return [np.asarray(v, dtype=np.float32) for v in outs]
        raise RuntimeError("SCRFDDetector backend is not initialized.")

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        min_face_px: Optional[int] = None,
        max_faces: Optional[int] = None,
    ) -> List[FaceDetection]:
        """
        Detects faces in `image_bgr` (HxWx3 uint8 BGR). Always returns `[]` on invalid,
        blank, or zero-detection frames (strict fail-closed, zero ghost faces).
        """
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            return []
        if image_bgr.ndim not in (2, 3):
            return []
        orig_h, orig_w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
        if orig_h < 20 or orig_w < 20:
            return []

        try:
            bgr = normalize_bgr_uint8(image_bgr)
        except ValueError:
            return []

        # Fast-reject constant/blank frames (variance == 0)
        if int(bgr.max()) - int(bgr.min()) < 4:
            return []

        canvas, scale, orig_w, orig_h = letterbox_640(bgr, input_size=self.input_size)
        blob = preprocess_scrfd_blob(canvas)
        raw_outputs = self._run_raw(blob)

        return decode_scrfd_outputs(
            outputs=raw_outputs,
            scale=scale,
            orig_w=orig_w,
            orig_h=orig_h,
            anchor_centers=self._anchor_centers,
            conf_threshold=self.conf_threshold if conf_threshold is None else float(conf_threshold),
            nms_threshold=self.nms_threshold,
            min_face_px=self.min_face_px if min_face_px is None else int(min_face_px),
            max_faces=max_faces,
        )
