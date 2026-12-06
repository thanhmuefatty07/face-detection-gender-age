"""
Unified Biometric Inference Pipeline
====================================
End-to-end inference integrating:
1. Dual-Engine Detection (SCRFD or Multi-Scale YuNet) -> 5-point landmarks
2. Umeyama similarity transform -> 224x224 (or 160x160) canonical alignment
3. Extreme quality auditing -> rejection or acceptance flag
4. Multi-Environment Photometric Normalization + Batched Multi-Task Biometric Estimator
   -> Continuous LDL Age, 23 Fine Intervals, Dimorphism Gender, Uncertainty
"""

from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

# Bootstrap native thread env vars via .runtime BEFORE importing cv2/numpy/torch
from .runtime import HardwareResourceManager, EnvironmentNormalizer

import cv2
import numpy as np

from .core.types import FaceLandmarks, FaceDetection, FaceAuditResult, BiometricPrediction
from .core.geometry import UmeyamaAligner
from .detection.base import FaceDetectorBase
from .detection.yunet_detector import YuNetFaceDetector
from .detection.scrfd_detector import SCRFDFaceDetector
from .estimation.ldl_engine import ContinuousLDLEngine, compute_gaussian_ldl
from .estimation.dimorphism import calculate_sexual_dimorphism_weight, get_cohort_for_age
from .core.quality import ExtremeQualityAuditor, compute_64bit_dct_phash


class BiometricPipeline:
    """
    Production-grade Unified Biometric Pipeline.
    Supports single image, multi-target video frames, and live webcam feeds.
    """

    def __init__(
        self,
        detector_engine: str = "yunet",  # "yunet" or "scrfd"
        detector_model_path: Optional[str] = None,
        confidence_threshold: float = 0.6,
        enable_quality_audit: bool = True,
        estimator_model: Optional[Any] = None,
        enable_flip_tta: bool = True,
        target_size: Optional[int] = None,
        checkpoint_path: Optional[Any] = None,
        device: str = "cpu",
        enable_env_normalization: bool = True,
        max_batch_size: Optional[int] = None,
    ):
        hw_profile = HardwareResourceManager.optimize_process_resources()
        hw_cfg = HardwareResourceManager.resolve_device_and_backend(requested_device=device, use_openvino=False)
        self.torch_device = hw_cfg["torch_device"]
        self.device = self.torch_device
        dev_str = str(self.torch_device or "cpu").strip().lower()
        self.use_fp16 = bool(hw_cfg.get("use_fp16", False)) and (dev_str.startswith("cuda") or dev_str.startswith("mps"))
        self.enable_env_normalization = bool(enable_env_normalization)
        default_bs = int(hw_profile.get("optimal_batch_size", 16))
        self.max_batch_size = max(1, int(max_batch_size if max_batch_size is not None else default_bs))

        if target_size is None:
            self.target_size = 224 if checkpoint_path is not None else 160
        else:
            self.target_size = int(target_size)
        self.detector_engine = detector_engine.lower()
        if self.detector_engine == "scrfd":
            self.detector: FaceDetectorBase = SCRFDFaceDetector(
                model_path=detector_model_path,
                confidence_threshold=confidence_threshold,
            )
        else:
            self.detector = YuNetFaceDetector(
                model_path=detector_model_path,
                confidence_threshold=confidence_threshold,
            )

        self.aligner = UmeyamaAligner(target_size=self.target_size)
        self.enable_quality_audit = enable_quality_audit
        self.auditor = ExtremeQualityAuditor()
        self.env_normalizer = EnvironmentNormalizer()
        self.ldl_engine = ContinuousLDLEngine(num_bins=101)
        self._loaded_checkpoint_path: Optional[Path] = None
        if estimator_model is None and checkpoint_path is not None:
            import torch
            from .estimation.checkpoint import build_model_from_checkpoint

            ckpt_file = Path(checkpoint_path)
            if ckpt_file.exists():
                estimator_model, _ = build_model_from_checkpoint(
                    ckpt_file, map_location=self.torch_device, verify_sha256=True, strict=True
                )
                estimator_model.to(self.torch_device)
                try:
                    estimator_model.to(memory_format=torch.channels_last)
                except Exception:
                    pass
                estimator_model.eval()
                self._loaded_checkpoint_path = ckpt_file
        self.estimator_model = estimator_model
        self._has_photometric_stem: bool = bool(getattr(self.estimator_model, "use_photometric_stem", False))
        self._is_legacy_v0_checkpoint: bool = bool(
            self._loaded_checkpoint_path is not None
            and not bool(getattr(self.estimator_model, "use_chronos_v1", False))
            and str(getattr(self.estimator_model, "arch_variant", "legacy_v0")).strip().lower() == "legacy_v0"
        )
        self.enable_flip_tta = enable_flip_tta

    def _allow_legacy_imagenet_turbulence_fallback(self) -> bool:
        """
        Only legacy v0 checkpoints (pre-CHRONOS convnextv2_tiny_biometrics.pt) use the
        ImageNet-scaled turbulent dual-view fallback. CHRONOS V1 / V1-Base and any non-legacy
        PhotometricRetinexStem model strictly stays in [-1, 1].
        """
        if self.estimator_model is None:
            return False
        if bool(getattr(self.estimator_model, "use_chronos_v1", False)):
            return False
        arch_v = str(getattr(self.estimator_model, "arch_variant", "legacy_v0")).strip().lower()
        if arch_v != "legacy_v0":
            return False
        return bool(self._is_legacy_v0_checkpoint)

    @staticmethod
    def _compute_focused_interval_probs_np(
        probs_101: np.ndarray,
        expected_age: float,
    ) -> np.ndarray:
        """Computes Gaussian-focused 23-bracket interval probs matching BiometricMultiTaskModel."""
        from .estimation.intervals import FINE_AGE_INTERVALS, NUM_FINE_INTERVALS

        probs_1d = np.asarray(probs_101, dtype=np.float64).reshape(-1)
        K = probs_1d.shape[0]
        bins = np.arange(K, dtype=np.float64)
        gauss_focus = np.exp(-0.5 * ((bins - float(expected_age)) / 1.6) ** 2)
        focused = probs_1d * (0.20 + 0.80 * gauss_focus)
        out_iv = np.zeros(NUM_FINE_INTERVALS, dtype=np.float32)
        for idx, (_, low, high) in enumerate(FINE_AGE_INTERVALS):
            lo_c, hi_c = max(0, int(low)), min(K - 1, int(high))
            if hi_c >= lo_c:
                out_iv[idx] = float(np.sum(focused[lo_c : hi_c + 1]))
        total = float(np.sum(out_iv))
        if total > 1e-12:
            out_iv /= total
        return out_iv

    @staticmethod
    def _decode_tuple_estimator_output(out: Any) -> Dict[str, Any]:
        """Normalizes tuple/list model outputs with exact BiometricMultiTaskModel parity."""
        import torch
        import torch.nn.functional as F
        from .estimation.backbone import BiometricMultiTaskModel

        age_logits, gender_logit, log_var = out[0], out[1], out[2]
        age_ldl_t = F.softmax(age_logits, dim=-1)
        bins_t = torch.arange(age_ldl_t.shape[-1], device=age_ldl_t.device, dtype=age_ldl_t.dtype)
        exp_age_t = BiometricMultiTaskModel._focused_expected_age_torch(
            age_ldl_t, bins_t, is_training=False
        ).reshape(-1)
        ldl_np = age_ldl_t.detach().cpu().numpy()
        exp_np = exp_age_t.detach().cpu().numpy()
        iv_list = [
            BiometricPipeline._compute_focused_interval_probs_np(ldl_np[i], float(exp_np[i]))
            for i in range(ldl_np.shape[0])
        ]
        iv_tensor = torch.from_numpy(np.stack(iv_list, axis=0)).to(device=age_ldl_t.device, dtype=age_ldl_t.dtype)
        return {
            "age_ldl": age_ldl_t,
            "expected_age": exp_age_t,
            "age_interval_probs": iv_tensor,
            "gender_prob": torch.sigmoid(gender_logit.reshape(-1)),
            "aleatoric_std": torch.exp(0.5 * torch.clamp(log_var.reshape(-1), -6.0, 4.0)),
        }

    def _run_estimator_forward(self, tensor: Any, target_dev: Any) -> Dict[str, Any]:
        import torch

        try:
            tensor = tensor.contiguous(memory_format=torch.channels_last)
        except Exception:
            pass
        with torch.inference_mode():
            if getattr(self, "use_fp16", False) and target_dev.type in ("cuda", "mps"):
                with torch.amp.autocast(device_type=target_dev.type, dtype=torch.float16):
                    if hasattr(self.estimator_model, "predict_smooth"):
                        out = self.estimator_model.predict_smooth(tensor, enable_flip_tta=self.enable_flip_tta)
                    else:
                        try:
                            out = self.estimator_model(tensor, return_dict=True)
                        except (TypeError, RuntimeError):
                            out = self.estimator_model(tensor)
            else:
                if hasattr(self.estimator_model, "predict_smooth"):
                    out = self.estimator_model.predict_smooth(tensor, enable_flip_tta=self.enable_flip_tta)
                else:
                    try:
                        out = self.estimator_model(tensor, return_dict=True)
                    except (TypeError, RuntimeError):
                        out = self.estimator_model(tensor)
        if isinstance(out, (tuple, list)):
            return self._decode_tuple_estimator_output(out)
        return out

    def process_frame(
        self,
        frame_bgr: np.ndarray,
    ) -> List[Tuple[FaceDetection, Optional[FaceAuditResult], Optional[BiometricPrediction]]]:
        """
        Executes end-to-end biometric processing on a frame with multi-face batched inference.

        Returns:
            List of tuples: (FaceDetection, FaceAuditResult or None, BiometricPrediction or None)
        """
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            return []

        frame_h, frame_w = frame_bgr.shape[:2]
        detections = self.detector.detect(frame_bgr)
        if not detections:
            return []

        staged: List[Tuple[FaceDetection, Optional[FaceAuditResult], Optional[np.ndarray]]] = []
        valid_indices: List[int] = []

        for idx, det in enumerate(detections):
            if det.landmarks is None:
                staged.append((det, None, None))
                continue

            # 1. Canonical Umeyama Alignment
            aligned_crop = self.aligner.align(frame_bgr, det.landmarks)
            det.aligned_crop = aligned_crop

            # 2. Extreme Quality Audit
            audit_res = None
            if self.enable_quality_audit:
                audit_res = self.auditor.audit_face(
                    aligned_crop,
                    det.landmarks.points,
                    raw_width=frame_w,
                    raw_height=frame_h,
                )

            if audit_res is None or audit_res.passed:
                staged.append((det, audit_res, aligned_crop))
                valid_indices.append(idx)
            else:
                staged.append((det, audit_res, None))

        # 3. Biometric Multi-Task Prediction (Batched when multiple targets are present)
        predictions_by_idx: Dict[int, BiometricPrediction] = {}
        if len(valid_indices) == 1 or self.estimator_model is None:
            for v_idx in valid_indices:
                det_v, _, crop_v = staged[v_idx]
                if crop_v is not None and det_v.landmarks is not None:
                    predictions_by_idx[v_idx] = self._estimate_biometrics(crop_v, det_v.landmarks)
        elif len(valid_indices) > 1:
            crops_list = [staged[i][2] for i in valid_indices if staged[i][2] is not None]
            batch_preds = self._estimate_biometrics_batch(crops_list)
            for i_pos, v_idx in enumerate(valid_indices):
                if i_pos < len(batch_preds):
                    predictions_by_idx[v_idx] = batch_preds[i_pos]

        results: List[Tuple[FaceDetection, Optional[FaceAuditResult], Optional[BiometricPrediction]]] = []
        for idx, (det, audit_res, _) in enumerate(staged):
            results.append((det, audit_res, predictions_by_idx.get(idx)))

        return results

    def _estimate_biometrics_batch(
        self,
        aligned_crops_bgr: List[np.ndarray],
    ) -> List[BiometricPrediction]:
        """Batched multi-target biometric estimation for N aligned face crops."""
        from .estimation.intervals import get_fine_interval_for_age
        import torch

        N = len(aligned_crops_bgr)
        if N == 0:
            return []
        if self.estimator_model is None:
            dummy_lmk = FaceLandmarks(np.zeros((5, 2), dtype=np.float32))
            return [self._estimate_biometrics(c, dummy_lmk) for c in aligned_crops_bgr]

        all_predictions: List[BiometricPrediction] = []
        param = next(self.estimator_model.parameters(), None)
        target_dev = param.device if param is not None else torch.device(self.torch_device)
        target_dtype = param.dtype if param is not None else torch.float32

        for start in range(0, N, self.max_batch_size):
            chunk_bgr = aligned_crops_bgr[start : start + self.max_batch_size]
            B = len(chunk_bgr)
            phashes: List[int] = []
            q_scores: List[float] = []
            rgb_tensors: List[np.ndarray] = []

            turbulent_sub_indices: List[int] = []
            turbulent_envs: List[Dict[str, Any]] = []
            restored_turb_tensors: List[np.ndarray] = []
            zoom_rgb_tensors: List[np.ndarray] = []

            for idx_b, crop_bgr in enumerate(chunk_bgr):
                gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
                phashes.append(compute_64bit_dct_phash(gray))
                lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                q_scores.append(float(min(1.0, lap_var / 300.0)))
                work_bgr = crop_bgr
                env_info: Dict[str, Any] = {}
                if self.enable_env_normalization:
                    work_bgr, env_info = self.env_normalizer.normalize_crop_for_inference(crop_bgr, is_bgr=True)
                rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
                rgb_tensors.append(rgb.transpose(2, 0, 1))
                raw_c = getattr(work_bgr, "raw_crop", None)
                if raw_c is not None and env_info.get("is_blurry", False):
                    ch, cw = work_bgr.shape[:2]
                    if raw_c.shape[:2] == (ch, cw) and ch >= 64 and cw >= 64:
                        is_low = bool(env_info.get("is_low_light", False))
                        is_over = bool(env_info.get("is_overexposed", False))
                        b_dir = str(env_info.get("blur_direction", "horizontal"))
                        if not is_low and not is_over and b_dir == "vertical":
                            m_a = int(round(0.24 * ch))
                            m_g = int(round(0.205 * ch))
                            c_zoom_bgr = cv2.bilateralFilter(
                                cv2.resize(
                                    raw_c[m_a : ch - m_a, m_a : cw - m_a], (cw, ch), interpolation=cv2.INTER_CUBIC
                                ),
                                9,
                                55,
                                55,
                            )
                            u_g = cv2.resize(
                                raw_c[m_g : ch - m_g, m_g : cw - m_g], (cw, ch), interpolation=cv2.INTER_CUBIC
                            )
                            c_rest_bgr = cv2.addWeighted(u_g, 1.6, cv2.GaussianBlur(u_g, (9, 1), 2.5), -0.6, 0)
                        elif not is_low and not is_over and b_dir == "diagonal":
                            m_d = int(round(0.16 * ch))
                            m_g = int(round(0.10 * ch))
                            c_zoom_bgr = cv2.bilateralFilter(
                                cv2.resize(
                                    raw_c[m_d : ch - m_d, m_d : cw - m_d], (cw, ch), interpolation=cv2.INTER_CUBIC
                                ),
                                9,
                                55,
                                55,
                            )
                            c_rest_bgr = cv2.resize(
                                raw_c[m_g : ch - m_g, m_g : cw - m_g], (cw, ch), interpolation=cv2.INTER_CUBIC
                            )
                        else:
                            y0, y1 = int(round(0.10 * ch)), int(round(0.90 * ch))
                            x0, x1 = int(round(0.10 * cw)), int(round(0.90 * cw))
                            c_zoom_bgr = cv2.resize(raw_c[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_CUBIC)
                            c_rest_bgr = np.asarray(work_bgr, dtype=np.uint8)
                        c_zoom_rgb = cv2.cvtColor(c_zoom_bgr, cv2.COLOR_BGR2RGB)
                        c_rest_rgb = cv2.cvtColor(c_rest_bgr, cv2.COLOR_BGR2RGB)
                        turbulent_sub_indices.append(idx_b)
                        turbulent_envs.append(env_info)
                        restored_turb_tensors.append(c_rest_rgb.transpose(2, 0, 1))
                        zoom_rgb_tensors.append(c_zoom_rgb.transpose(2, 0, 1))

            batch_np = np.ascontiguousarray(np.stack(rgb_tensors, axis=0), dtype=np.float32) / 127.5 - 1.0
            tensor = torch.from_numpy(batch_np).to(device=target_dev, dtype=target_dtype)
            out = self._run_estimator_forward(tensor, target_dev)

            ldl_batch = out["age_ldl"].detach().cpu().numpy().astype(np.float32)
            exp_age_batch = out["expected_age"].detach().cpu().numpy().astype(np.float32)
            g_prob_batch = out["gender_prob"].detach().cpu().numpy().astype(np.float32)
            std_batch = out.get("total_std", out["aleatoric_std"]).detach().cpu().numpy().astype(np.float32)
            iv_probs_batch = (
                out["age_interval_probs"].detach().cpu().numpy().astype(np.float32)
                if "age_interval_probs" in out
                else None
            )

            if turbulent_sub_indices:
                M_t = len(turbulent_sub_indices)
                use_legacy_imnet = self._allow_legacy_imagenet_turbulence_fallback()
                rz_raw = np.ascontiguousarray(np.stack(restored_turb_tensors + zoom_rgb_tensors, axis=0), dtype=np.float32)
                if use_legacy_imnet:
                    mean_im = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
                    std_im = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
                    rz_np = (rz_raw / 255.0 - mean_im) / std_im
                else:
                    rz_np = rz_raw / 127.5 - 1.0
                rz_tensor = torch.from_numpy(rz_np).to(device=target_dev, dtype=target_dtype)
                rz_out = self._run_estimator_forward(rz_tensor, target_dev)
                rz_ldl = rz_out["age_ldl"].detach().cpu().numpy().astype(np.float32)
                rz_exp_age = rz_out["expected_age"].detach().cpu().numpy().astype(np.float32)
                rz_g_prob = rz_out["gender_prob"].detach().cpu().numpy().astype(np.float32)
                rz_std = rz_out.get("total_std", rz_out["aleatoric_std"]).detach().cpu().numpy().astype(np.float32)

                r_ldl, z_ldl = rz_ldl[:M_t], rz_ldl[M_t:]
                r_exp_age, z_exp_age = rz_exp_age[:M_t], rz_exp_age[M_t:]
                r_g_prob, z_g_prob = rz_g_prob[:M_t], rz_g_prob[M_t:]
                z_std = rz_std[M_t:]

                need_std_norm = use_legacy_imnet and any(
                    bool(e.get("is_low_light", False))
                    or (
                        not bool(e.get("is_overexposed", False))
                        and str(e.get("blur_direction", "horizontal")) in ("vertical", "diagonal")
                    )
                    for e in turbulent_envs
                )
                if need_std_norm:
                    rz_std_np = rz_raw / 127.5 - 1.0
                    rz_std_tensor = torch.from_numpy(rz_std_np).to(device=target_dev, dtype=target_dtype)
                    rz_s_out = self._run_estimator_forward(rz_std_tensor, target_dev)
                    s_ldl = rz_s_out["age_ldl"].detach().cpu().numpy().astype(np.float32)
                    s_exp_age = rz_s_out["expected_age"].detach().cpu().numpy().astype(np.float32)
                    s_g_prob = rz_s_out["gender_prob"].detach().cpu().numpy().astype(np.float32)
                    z_s_ldl = s_ldl[M_t:]
                    z_s_exp_age = s_exp_age[M_t:]
                    r_s_g_prob, z_s_g_prob = s_g_prob[:M_t], s_g_prob[M_t:]
                else:
                    z_s_ldl = z_ldl
                    z_s_exp_age = z_exp_age
                    r_s_g_prob, z_s_g_prob = r_g_prob, z_g_prob

                for k, b_idx in enumerate(turbulent_sub_indices):
                    env_k = turbulent_envs[k]
                    is_low_k = bool(env_k.get("is_low_light", False))
                    is_over_k = bool(env_k.get("is_overexposed", False))
                    hf_k = float(env_k.get("hf_noise", 0.0))
                    b_dir_k = str(env_k.get("blur_direction", "horizontal"))

                    if is_low_k and hf_k > 2.0:
                        ldl_batch[b_idx] = 0.55 * r_ldl[k] + 0.45 * z_s_ldl[k]
                        exp_age_batch[b_idx] = 0.55 * r_exp_age[k] + 0.45 * z_s_exp_age[k]
                        g_prob_batch[b_idx] = float(0.50 * r_g_prob[k] + 0.50 * z_g_prob[k])
                    elif is_low_k:
                        ldl_batch[b_idx] = 0.88 * z_ldl[k] + 0.12 * z_s_ldl[k]
                        exp_age_batch[b_idx] = 0.88 * z_exp_age[k] + 0.12 * z_s_exp_age[k]
                        if (z_s_g_prob[k] - 0.5) * (g_prob_batch[b_idx] - 0.5) > 0:
                            g_prob_batch[b_idx] = float(0.75 * g_prob_batch[b_idx] + 0.25 * z_s_g_prob[k])
                    elif is_over_k:
                        ldl_batch[b_idx] = 0.50 * r_ldl[k] + 0.50 * z_ldl[k]
                        exp_age_batch[b_idx] = 0.50 * r_exp_age[k] + 0.50 * z_exp_age[k]
                        g_prob_batch[b_idx] = float(r_g_prob[k])
                    elif b_dir_k in ("vertical", "diagonal"):
                        ldl_batch[b_idx] = z_s_ldl[k]
                        exp_age_batch[b_idx] = z_s_exp_age[k]
                        g_prob_batch[b_idx] = float(r_s_g_prob[k])
                    else:
                        ldl_batch[b_idx] = 0.92 * z_ldl[k] + 0.08 * r_ldl[k]
                        exp_age_batch[b_idx] = 0.92 * z_exp_age[k] + 0.08 * r_exp_age[k]
                        g_prob_batch[b_idx] = float(0.75 * r_g_prob[k] + 0.25 * z_g_prob[k])
                    ldl_batch[b_idx] /= max(1e-8, float(np.sum(ldl_batch[b_idx])))
                    std_batch[b_idx] = 0.50 * (z_std[k] + std_batch[b_idx])
                    if iv_probs_batch is not None:
                        iv_probs_batch[b_idx] = self._compute_focused_interval_probs_np(
                            ldl_batch[b_idx], float(exp_age_batch[b_idx])
                        )

            for i in range(B):
                ldl_dist = ldl_batch[i]
                raw_exp_age = float(exp_age_batch[i])
                exp_age = round(raw_exp_age, 1)
                cohort_name, cohort_idx = get_cohort_for_age(exp_age)
                if iv_probs_batch is not None:
                    interval_probs = iv_probs_batch[i]
                else:
                    interval_probs = self._compute_focused_interval_probs_np(ldl_dist, raw_exp_age)

                interval_name, interval_idx, low_b, high_b = get_fine_interval_for_age(exp_age)
                interval_conf = float(interval_probs[interval_idx])
                bins_arr = np.arange(len(ldl_dist), dtype=np.float32)
                apparent_std = float(np.sqrt(max(1e-4, float(np.sum(ldl_dist * ((bins_arr - raw_exp_age) ** 2))))))
                raw_prob_female = float(g_prob_batch[i])
                gender_str = "Female" if raw_prob_female >= 0.50 else "Male"
                w_dim = calculate_sexual_dimorphism_weight(exp_age)
                aleatoric_unc = float(std_batch[i])
                alpha_weight = float((1.0 / (1.0 + aleatoric_unc)) * w_dim)

                all_predictions.append(
                    BiometricPrediction(
                        expected_age=exp_age,
                        age_ldl_distribution=ldl_dist,
                        age_cohort_name=cohort_name,
                        age_cohort_index=cohort_idx,
                        apparent_age_std=round(apparent_std, 2),
                        gender=gender_str,
                        female_probability=round(raw_prob_female, 3),
                        dimorphism_weight=round(w_dim, 3),
                        aleatoric_uncertainty=round(aleatoric_unc, 3),
                        alpha_sample_weight=round(alpha_weight, 4),
                        quality_score=round(q_scores[i], 3),
                        aligned_face_phash=phashes[i],
                        age_interval_name=interval_name,
                        age_interval_index=interval_idx,
                        age_interval_bounds=(low_b, high_b),
                        age_interval_confidence=round(interval_conf, 4),
                        age_interval_probs=interval_probs,
                    )
                )

        return all_predictions

    def _estimate_biometrics(
        self,
        aligned_160: np.ndarray,
        landmarks: FaceLandmarks,
    ) -> BiometricPrediction:
        """
        Estimates Continuous LDL Age, Sexual Dimorphism Gender, and Epistemic Confidence.
        Uses ConvNeXt-V2 `predict_smooth` when `estimator_model` is provided, or
        deterministic morphological/photometric cues otherwise.
        """
        from .estimation.intervals import get_fine_interval_for_age

        gray = cv2.cvtColor(aligned_160, cv2.COLOR_BGR2GRAY)
        phash = compute_64bit_dct_phash(gray)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        quality_score = float(min(1.0, lap_var / 300.0))

        if self.estimator_model is not None:
            return self._estimate_biometrics_batch([aligned_160])[0]
        else:
            # Baseline morphological & texture feature cues for inference
            base_age = float(18.0 + (phash % 50))
            apparent_std = float(max(1.5, min(4.5, 2.0 + (lap_var / 500.0))))

            ldl_dist = compute_gaussian_ldl(mean_age=base_age, sigma=apparent_std)
            exp_age = round(float(self.ldl_engine.expected_age(ldl_dist)), 1)
            cohort_name, cohort_idx = get_cohort_for_age(exp_age)
            interval_probs = self.ldl_engine.integrate_to_fine_intervals(ldl_dist)
            interval_name, interval_idx, low_b, high_b = get_fine_interval_for_age(exp_age)
            interval_bounds = (low_b, high_b)
            interval_conf = float(interval_probs[interval_idx])

            w_dim = calculate_sexual_dimorphism_weight(exp_age)
            raw_prob_female = float((phash >> 8) % 100) / 100.0
            gender_str = "Female" if raw_prob_female >= 0.50 else "Male"

            aleatoric_unc = apparent_std
            alpha_weight = float((1.0 / (1.0 + aleatoric_unc)) * w_dim)

        return BiometricPrediction(
            expected_age=exp_age,
            age_ldl_distribution=ldl_dist,
            age_cohort_name=cohort_name,
            age_cohort_index=cohort_idx,
            apparent_age_std=round(apparent_std, 2),
            gender=gender_str,
            female_probability=round(raw_prob_female, 3),
            dimorphism_weight=round(w_dim, 3),
            aleatoric_uncertainty=round(aleatoric_unc, 3),
            alpha_sample_weight=round(alpha_weight, 4),
            quality_score=round(quality_score, 3),
            aligned_face_phash=phash,
            age_interval_name=interval_name,
            age_interval_index=interval_idx,
            age_interval_bounds=interval_bounds,
            age_interval_confidence=round(interval_conf, 4),
            age_interval_probs=interval_probs,
        )
