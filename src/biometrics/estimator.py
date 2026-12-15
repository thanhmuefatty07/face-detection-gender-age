"""
Torch-Free CHRONOS-HybridNet V2 Flagship ONNX / OpenVINO Inference Engine
=========================================================================
Executes our certified 96.71M-parameter `chronos_v2_flagship.onnx` (opset-17,
baked `provenance_mode="chronological"` + Stage-3 `T_age=0.91598`,
`T_gender=1.05945`, `gender_bias=+0.25`) with ZERO PyTorch imports:
  - OpenVINO CPU (`INFERENCE_PRECISION_HINT="f32"`, disk cache keyed by
    blake2b of `onnx_sha256 | f32 | ov_version`).
  - ONNX Runtime (`CUDAExecutionProvider` / `CoreMLExecutionProvider` / `CPUExecutionProvider`).
  - Exact `RGB float32 / 127.5 - 1.0` preprocessing (zero pre-Retinex mutation).
  - Optional single-batch Horizontal Flip-TTA.
  - Exact 1D `pred_age`-band Mondrian Conformal-90 range + 23-bracket labels.
"""

from __future__ import annotations

import hashlib
import math
import os
import platform
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from .conformal import (
    ConformalAgeCalibrator,
    compute_tight_age_interval,
    decode_age_bracket_23,
)
from .geometry import normalize_bgr_uint8
from .models import (
    MODEL_REGISTRY,
    compute_sha256,
    prepare_safe_ov_cache_dir,
    resolve_verified_model,
)
from .types import BiometricEstimate

FLAGSHIP_INPUT_SIZE: int = 224
_AGE_BINS_101: np.ndarray = np.arange(101, dtype=np.float32)


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def preprocess_aligned_crops(
    crops_bgr: Sequence[np.ndarray],
    input_size: int = FLAGSHIP_INPUT_SIZE,
) -> np.ndarray:
    """
    Converts a list of aligned BGR crops into contiguous NCHW RGB float32
    scaled strictly to `[-1.0, 1.0]` (`x / 127.5 - 1.0`).
    Standard uint8 3-ch BGR crops pass through `normalize_bgr_uint8` bit-identically untouched.
    """
    tensors: List[np.ndarray] = []
    for crop in crops_bgr:
        try:
            bgr = normalize_bgr_uint8(crop)
        except ValueError as exc:
            raise ValueError("Each aligned crop must be a valid non-empty image array.") from exc
        if bgr.shape[0] != input_size or bgr.shape[1] != input_size:
            interp = cv2.INTER_AREA if min(bgr.shape[:2]) > input_size else cv2.INTER_LINEAR
            bgr = cv2.resize(bgr, (input_size, input_size), interpolation=interp)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensors.append(rgb.transpose(2, 0, 1))

    batch = np.stack(tensors, axis=0).astype(np.float32)
    batch = batch * (1.0 / 127.5) - 1.0
    return np.ascontiguousarray(batch, dtype=np.float32)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_rows, n_cols = arr.shape
    out = np.empty((n_rows, n_cols), dtype=np.float32)
    for i in range(n_rows):
        row = arr[i]
        if not np.all(np.isfinite(row)):
            out[i] = 1.0 / float(max(1, n_cols))
            continue
        shifted = row - float(np.max(row))
        exps = np.exp(shifted)
        denom = float(np.sum(exps))
        if not math.isfinite(denom) or denom <= 1e-12:
            out[i] = 1.0 / float(max(1, n_cols))
        else:
            out[i] = (exps / denom).astype(np.float32)
    return out


def _sigmoid(x: float) -> float:
    xc = max(-30.0, min(30.0, float(x)))
    return float(1.0 / (1.0 + math.exp(-xc)))


def _l2_normalize_rows(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.clip(norms, 1e-6, None)).astype(np.float32)


class FlagshipEstimator:
    """
    100% Torch-free CHRONOS-HybridNet V2 Flagship inference engine.
    Supports `backend="auto" | "openvino" | "onnxruntime"` and optional Flip-TTA.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        calibration_path: Optional[str | Path] = None,
        models_dir: Optional[str | Path] = None,
        backend: str = "auto",
        flip_tta: bool = False,
        max_batch_size: int = 4,
        num_threads: Optional[int] = None,
        verify_sha256: bool = True,
    ) -> None:
        self.input_size = FLAGSHIP_INPUT_SIZE
        self.flip_tta = bool(flip_tta)
        self.max_batch_size = int(max(1, max_batch_size))
        self._infer_lock = threading.Lock()

        self.model_path: Path = resolve_verified_model(
            "flagship_onnx",
            model_path=model_path,
            models_dir=models_dir,
            verify_sha256=verify_sha256,
        )
        # Avoid re-reading 387 MiB from disk when resolve_verified_model already verified the exact pinned SHA-256
        self._model_sha256: str = (
            MODEL_REGISTRY["flagship_onnx"].sha256
            if verify_sha256
            else compute_sha256(self.model_path)
        )
        self.calibrator: ConformalAgeCalibrator = ConformalAgeCalibrator.from_json_file(
            calibration_path=calibration_path,
            models_dir=models_dir,
            verify_sha256=verify_sha256,
        )
        if num_threads is not None:
            self._num_threads = max(1, int(num_threads))
        elif _is_apple_silicon():
            self._num_threads = min(6, max(1, os.cpu_count() or 4))
        else:
            self._num_threads = min(4, max(1, os.cpu_count() or 4))

        self.backend_name: str = ""
        self._ort_session = None
        self._ort_input_name: str = ""
        self._ort_output_names: List[str] = []
        self._ov_compiled = None
        self._ov_request = None
        self._ov_input_name: str = ""
        self._ov_output_names: List[str] = []

        self._init_backend(str(backend).strip().lower())

    def _init_backend(self, requested: str) -> None:
        if requested not in ("auto", "openvino", "onnxruntime"):
            raise ValueError(f"Unsupported backend {requested!r}; expected 'auto', 'openvino', or 'onnxruntime'.")

        if requested == "openvino":
            self._init_openvino()
            return
        if requested == "onnxruntime":
            self._init_onnxruntime()
            return

        # Auto policy:
        #   - NVIDIA CUDA ORT when available
        #   - Apple Silicon (macOS arm64): ONNX Runtime CPU (CoreML strictly excluded due to
        #     measured +5.14y / -18.2% gender corruption on ConvNeXtV2 GRN B>=2 Flip-TTA;
        #     ORT CPU nt=6 is ~38-40% faster & ~445 MiB lower RSS than OpenVINO CPU on M1 Pro)
        #   - x86 / Windows / Linux: OpenVINO CPU f32 (fallback ORT CPU)
        if self._has_ort_gpu_provider() or _is_apple_silicon():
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
            return "CUDAExecutionProvider" in avail
        except Exception:
            return False

    def _init_onnxruntime(self) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not providers:
            providers = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self._num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.log_severity_level = 3

        self._ort_session = ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=providers)
        self._ort_input_name = self._ort_session.get_inputs()[0].name
        self._ort_output_names = [o.name for o in self._ort_session.get_outputs()]
        active = self._ort_session.get_providers()[0]
        self.backend_name = f"onnxruntime:{active}"

    def _init_openvino(self) -> None:
        import openvino as ov

        core = ov.Core()
        ov_ver = getattr(ov, "__version__", "unknown")
        cache_key = hashlib.blake2b(
            f"flagship_v2|{self._model_sha256}|f32|{ov_ver}|{self.input_size}".encode("utf-8"),
            digest_size=8,
        ).hexdigest()
        cache_dir = prepare_safe_ov_cache_dir(self.model_path.parent, f"flagship_{cache_key}")
        if cache_dir is not None:
            core.set_property({"CACHE_DIR": str(cache_dir)})

        compile_props = {
            "PERFORMANCE_HINT": "LATENCY",
            "INFERENCE_PRECISION_HINT": "f32",
            "INFERENCE_NUM_THREADS": self._num_threads,
        }
        # Compile directly from file path so OpenVINO reuses its cached .blob without
        # re-parsing the 387 MiB ONNX protobuf on every startup (major RSS & latency win).
        compiled = core.compile_model(str(self.model_path), "CPU", compile_props)
        in_shape = compiled.inputs[0].partial_shape
        expected_ps = ov.PartialShape([-1, 3, self.input_size, self.input_size])
        needs_reshape = (
            len(in_shape) != 4
            or in_shape[0].is_static
            or not in_shape.compatible(expected_ps)
        )
        if needs_reshape:
            del compiled
            ov_model = core.read_model(str(self.model_path))
            ov_model.inputs[0].get_node().set_partial_shape(
                ov.PartialShape([-1, 3, self.input_size, self.input_size])
            )
            ov_model.validate_nodes_and_infer_types()
            compiled = core.compile_model(ov_model, "CPU", compile_props)
            del ov_model

        self._ov_compiled = compiled
        self._ov_request = self._ov_compiled.create_infer_request()
        self._ov_input_name = self._ov_compiled.inputs[0].any_name
        self._ov_output_names = [out.any_name for out in self._ov_compiled.outputs]
        self.backend_name = "openvino:CPU:f32"

    def _run_forward(self, batch_nchw: np.ndarray) -> Dict[str, np.ndarray]:
        with self._infer_lock:
            if self._ov_request is not None:
                raw_dict = self._ov_request.infer({self._ov_input_name: batch_nchw})
                named: Dict[str, np.ndarray] = {}
                for out_port, arr in raw_dict.items():
                    name = out_port.any_name if hasattr(out_port, "any_name") else str(out_port)
                    named[name] = np.array(arr, dtype=np.float32, copy=True)
                return self._normalize_output_map(named)
            if self._ort_session is not None:
                outs = self._ort_session.run(self._ort_output_names, {self._ort_input_name: batch_nchw})
                named = {
                    name: np.asarray(val, dtype=np.float32)
                    for name, val in zip(self._ort_output_names, outs, strict=True)
                }
                return self._normalize_output_map(named)
        raise RuntimeError("FlagshipEstimator backend is not initialized.")

    @staticmethod
    def _normalize_output_map(named: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        required = ("age_logits", "gender_logit", "log_variance", "reid_embedding")
        if all(k in named for k in required):
            return named

        # Shape-based fallback if ONNX output names were stripped
        mapped: Dict[str, np.ndarray] = dict(named)
        scalars: List[np.ndarray] = []
        for arr in named.values():
            if arr.ndim == 2 and arr.shape[1] == 101 and "age_logits" not in mapped:
                mapped["age_logits"] = arr
            elif arr.ndim == 2 and arr.shape[1] == 128 and "reid_embedding" not in mapped:
                mapped["reid_embedding"] = arr
            elif arr.ndim == 2 and arr.shape[1] == 23 and "age_interval_logits" not in mapped:
                mapped["age_interval_logits"] = arr
            elif arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1):
                scalars.append(arr.reshape(-1))
        if "gender_logit" not in mapped and len(scalars) >= 1:
            mapped["gender_logit"] = scalars[0]
        if "log_variance" not in mapped and len(scalars) >= 2:
            mapped["log_variance"] = scalars[1]
        return mapped

    def predict_batch(
        self,
        aligned_crops_bgr: Sequence[np.ndarray],
        flip_tta: Optional[bool] = None,
    ) -> List[BiometricEstimate]:
        """
        Runs calibrated Flagship V2 inference on a batch of aligned 224x224 BGR face crops.
        Automatically chunks large face batches via `self.max_batch_size` to cap peak RAM.
        """
        total = len(aligned_crops_bgr)
        if total == 0:
            return []

        use_tta = self.flip_tta if flip_tta is None else bool(flip_tta)
        if total > self.max_batch_size:
            chunked_results: List[BiometricEstimate] = []
            for start in range(0, total, self.max_batch_size):
                chunked_results.extend(
                    self._predict_chunk(aligned_crops_bgr[start : start + self.max_batch_size], use_tta=use_tta)
                )
            return chunked_results
        return self._predict_chunk(aligned_crops_bgr, use_tta=use_tta)

    def _predict_chunk(
        self,
        aligned_crops_bgr: Sequence[np.ndarray],
        use_tta: bool,
    ) -> List[BiometricEstimate]:
        n = len(aligned_crops_bgr)
        batch_x = preprocess_aligned_crops(aligned_crops_bgr, input_size=self.input_size)

        if use_tta:
            batch_flip = np.ascontiguousarray(batch_x[:, :, :, ::-1], dtype=np.float32)
            fused_in = np.ascontiguousarray(np.concatenate([batch_x, batch_flip], axis=0), dtype=np.float32)
            out = self._run_forward(fused_in)

            probs_cat = _softmax_rows(out["age_logits"])
            probs_101 = 0.5 * (probs_cat[:n] + probs_cat[n:])
            probs_101 = probs_101 / np.clip(np.sum(probs_101, axis=-1, keepdims=True), 1e-12, None)

            g_cat = out["gender_logit"].reshape(2 * n)
            gender_logits = 0.5 * (g_cat[:n] + g_cat[n:])

            lv_cat = np.clip(out["log_variance"].reshape(2 * n), -6.0, 5.0)
            std_cat = np.exp(0.5 * lv_cat)
            aleatoric_stds = 0.5 * (std_cat[:n] + std_cat[n:])

            reid_cat = out["reid_embedding"].reshape(2 * n, -1)
            reid_embs = _l2_normalize_rows(0.5 * (reid_cat[:n] + reid_cat[n:]))
        else:
            out = self._run_forward(batch_x)
            probs_101 = _softmax_rows(out["age_logits"])
            gender_logits = out["gender_logit"].reshape(n)
            lv = np.clip(out["log_variance"].reshape(n), -6.0, 5.0)
            aleatoric_stds = np.exp(0.5 * lv)
            reid_embs = _l2_normalize_rows(out["reid_embedding"].reshape(n, -1))

        expected_ages = np.sum(probs_101 * _AGE_BINS_101[None, :], axis=-1)
        results: List[BiometricEstimate] = []

        for i in range(n):
            exp_age = float(np.clip(expected_ages[i], 0.0, 100.0))
            raw_std = float(aleatoric_stds[i])
            if not math.isfinite(raw_std) or raw_std < 0.0:
                raw_std = self.calibrator.std_floor
            conf_iv = self.calibrator.predict_interval(pred_age=exp_age, aleatoric_std=raw_std)
            tight_lo, tight_hi, _, _ = compute_tight_age_interval(
                expected_age=exp_age,
                probs_101=probs_101[i],
                conformal_interval=conf_iv,
                min_width=2,
            )

            bracket_name, bracket_idx, bracket_conf, probs_23 = decode_age_bracket_23(
                expected_age=exp_age,
                probs_101=probs_101[i],
            )

            g_logit = float(gender_logits[i])
            if not math.isfinite(g_logit):
                g_logit = 0.0
            p_female = _sigmoid(g_logit)
            gender = "Female" if p_female >= 0.5 else "Male"
            gender_conf = p_female if gender == "Female" else (1.0 - p_female)

            results.append(
                BiometricEstimate(
                    age_expected=exp_age,
                    age_range_90=(conf_iv.age_lo, conf_iv.age_hi),
                    age_range_label=conf_iv.label,
                    age_bracket_23=bracket_name,
                    age_bracket_index=bracket_idx,
                    age_bracket_confidence=bracket_conf,
                    age_band_conformal=conf_iv.age_band,
                    aleatoric_std=conf_iv.sigma,
                    conformal_quantile_90=conf_iv.quantile_90,
                    gender=gender,
                    gender_confidence=gender_conf,
                    female_probability=p_female,
                    gender_logit=g_logit,
                    reid_embedding=reid_embs[i].astype(np.float32),
                    age_probs_101=probs_101[i].astype(np.float32),
                    age_interval_probs_23=probs_23.astype(np.float32),
                    age_range_tight=(tight_lo, tight_hi),
                )
            )

        return results

    def predict(
        self,
        aligned_crop_bgr: np.ndarray,
        flip_tta: Optional[bool] = None,
    ) -> BiometricEstimate:
        """Runs calibrated Flagship V2 inference on a single aligned 224x224 BGR face crop."""
        return self.predict_batch([aligned_crop_bgr], flip_tta=flip_tta)[0]
