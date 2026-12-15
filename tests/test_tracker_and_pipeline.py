"""
Tests for Pure-NumPy ByteTracker (128-D Re-ID), TargetLocker & Unified Pipeline/CLI
===================================================================================
Covers:
  - Pure-NumPy exact Hungarian solver (`linear_sum_assignment_np`) vs brute force
  - ByteTracker 128-D Re-ID anti-swap gating & occlusion recovery preserving track_id
  - TargetLocker range-only temporal stability (deadband hysteresis, calibration-preserving gender EMA)
  - Unified BiometricPipeline on blank & synthetic frames + range-only HUD drawing
  - CLI unreadable image (`bgr is None`) non-zero exit code, missing file exit code, & `--json` schema
"""

from __future__ import annotations

import itertools
import json
import math
import re
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest

import run_client
from src.biometrics import cli as biometrics_cli
from src.biometrics.conformal import ConformalAgeCalibrator
from src.biometrics.geometry import ARCFACE_CANONICAL_224
from src.biometrics.pipeline import AsyncBiometricPipeline, BiometricPipeline, draw_range_hud
from src.biometrics.tracker import (
    ByteTracker,
    TargetLocker,
    TrackDetection,
    linear_sum_assignment_np,
)
from src.biometrics.types import BiometricEstimate, BoundingBox, FaceDetection, HeadPose


def _make_unit_vec(seed: int, dim: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(dim,)).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _make_estimate(
    age: float = 28.0,
    std: float = 2.5,
    gender_logit: float = 3.0,
    reid_seed: int = 1,
) -> BiometricEstimate:
    p_female = 1.0 / (1.0 + math.exp(-gender_logit))
    gender = "Female" if p_female >= 0.5 else "Male"
    conf = p_female if gender == "Female" else (1.0 - p_female)
    lo = max(0, int(round(age - 2.3205 * std)))
    hi = min(100, int(round(age + 2.3205 * std)))
    probs_101 = np.zeros(101, dtype=np.float32)
    probs_101[int(round(np.clip(age, 0, 100)))] = 1.0
    return BiometricEstimate(
        age_expected=age,
        age_range_90=(lo, hi),
        age_range_label=f"{lo}-{hi}y",
        age_bracket_23="26-30",
        age_bracket_index=8,
        age_bracket_confidence=0.85,
        age_band_conformal="18-39",
        aleatoric_std=std,
        conformal_quantile_90=2.3205,
        gender=gender,
        gender_confidence=conf,
        female_probability=p_female,
        gender_logit=gender_logit,
        reid_embedding=_make_unit_vec(reid_seed, dim=128),
        age_probs_101=probs_101,
    )


def test_pure_numpy_hungarian_matches_bruteforce_optimal() -> None:
    rng = np.random.default_rng(42)
    for n_rows, n_cols in ((3, 3), (4, 4), (3, 5), (5, 3), (1, 4), (4, 1)):
        cost = rng.uniform(0.0, 10.0, size=(n_rows, n_cols))
        r_idx, c_idx = linear_sum_assignment_np(cost)
        got_total = float(cost[r_idx, c_idx].sum())

        k = min(n_rows, n_cols)
        if n_rows <= n_cols:
            best = min(
                sum(float(cost[i, perm[i]]) for i in range(k))
                for perm in itertools.permutations(range(n_cols), k)
            )
        else:
            best = min(
                sum(float(cost[perm[j], j]) for j in range(k))
                for perm in itertools.permutations(range(n_rows), k)
            )
        assert math.isclose(got_total, best, rel_tol=1e-9, abs_tol=1e-9)

    r_empty, c_empty = linear_sum_assignment_np(np.empty((0, 3)))
    assert r_empty.size == 0 and c_empty.size == 0


def test_bytetracker_128d_reid_recovery_and_antiswap() -> None:
    tracker = ByteTracker(track_thresh=0.50, low_thresh=0.20, reid_thresh=0.45, max_time_lost=10)
    emb_a = _make_unit_vec(101, dim=128)
    emb_b = _make_unit_vec(202, dim=128)

    # Frame 1: two distinct subjects
    t1 = tracker.update(
        [
            TrackDetection(bbox=(50.0, 50.0, 150.0, 150.0), score=0.95, reid_feat=emb_a, det_index=0),
            TrackDetection(bbox=(300.0, 50.0, 400.0, 150.0), score=0.93, reid_feat=emb_b, det_index=1),
        ]
    )
    assert len(t1) == 2
    id_by_det = {t.last_det_index: t.track_id for t in t1}
    id_a, id_b = id_by_det[0], id_by_det[1]
    assert id_a != id_b

    # Frames 2-4: Subject A fully occluded (absent), Subject B remains visible
    for _ in range(3):
        t_mid = tracker.update(
            [TrackDetection(bbox=(302.0, 51.0, 402.0, 151.0), score=0.92, reid_feat=emb_b, det_index=0)]
        )
        assert len(t_mid) == 1 and t_mid[0].track_id == id_b

    # Frame 5: Subject A reappears shifted spatially with matching 128-D Re-ID -> must recover id_a!
    emb_a_noisy = emb_a + 0.05 * _make_unit_vec(303, dim=128)
    emb_a_noisy /= np.linalg.norm(emb_a_noisy)
    t_rec = tracker.update(
        [
            TrackDetection(bbox=(160.0, 70.0, 260.0, 170.0), score=0.91, reid_feat=emb_a_noisy, det_index=0),
            TrackDetection(bbox=(304.0, 52.0, 404.0, 152.0), score=0.92, reid_feat=emb_b, det_index=1),
        ]
    )
    rec_map = {t.last_det_index: t.track_id for t in t_rec}
    assert rec_map[0] == id_a, f"Expected Re-ID recovery of track {id_a}, got {rec_map[0]}"
    assert rec_map[1] == id_b


def test_target_locker_range_stability_and_gender_glitch_resistance() -> None:
    locker = TargetLocker(lock_frames=4, range_hysteresis_years=0.60)
    ranges = []
    # 6 frames with small jitter around 28.0y and Female logit +3.2
    for step, jitter in enumerate((0.0, 0.25, -0.30, 0.20, -0.15, 0.10), start=1):
        est = _make_estimate(age=28.0 + jitter, std=2.5, gender_logit=3.2, reid_seed=1)
        smoothed, locked, n_obs = locker.update(track_id=1, estimate=est)
        ranges.append(smoothed.age_range_label)
        assert n_obs == step
        assert locked == (step >= 4)
        assert smoothed.gender == "Female"
        assert re.match(r"^\d+-\d+y \| Female \d+%$", smoothed.hud_label())

    # Range must remain rock-solid without flickering
    assert len(set(ranges)) == 1

    # Single-frame opposite gender glitch must NOT flip locked Female track
    glitch = _make_estimate(age=28.0, std=2.5, gender_logit=-1.5, reid_seed=1)
    after_glitch, _, _ = locker.update(track_id=1, estimate=glitch)
    assert after_glitch.gender == "Female"

    locker.prune_inactive([])
    assert locker._states == {}


def test_target_locker_gender_ema_preserves_calibration_and_glitch_immunity() -> None:
    locker = TargetLocker(lock_frames=5, gender_ema_alpha=0.25)
    weak_female_logit = math.log(0.55 / 0.45)  # P(Female) == 0.55

    # (1) Persistent weak P=0.55 stream over 30 frames must NOT inflate to 98%+ fake confidence
    for step in range(1, 31):
        smoothed, locked, n_obs = locker.update(
            track_id=1,
            estimate=_make_estimate(age=30.0, std=2.5, gender_logit=weak_female_logit, reid_seed=11),
        )
        assert n_obs == step
        assert locked == (step >= 5)
        assert smoothed.gender == "Female"
        assert smoothed.female_probability < 0.62
        assert smoothed.gender_confidence < 0.62
    assert math.isclose(smoothed.female_probability, 0.55, abs_tol=1e-6)
    assert math.isclose(smoothed.gender_confidence, 0.55, abs_tol=1e-6)

    # (2) Noisy weak stream jittering around P=0.55 over 30 frames stays calibrated (< 0.62)
    for step in range(1, 31):
        jitter = 0.12 if (step % 2 == 0) else -0.12
        noisy, locked, _ = locker.update(
            track_id=2,
            estimate=_make_estimate(age=30.0, std=2.5, gender_logit=weak_female_logit + jitter, reid_seed=12),
        )
        assert noisy.female_probability < 0.62
        assert noisy.gender_confidence < 0.62
    assert locked is True
    assert 0.48 < noisy.female_probability < 0.62

    # (3) Symmetric persistent weak Male stream (P(Female)=0.45 -> P(Male)=0.55) stays calibrated
    for _ in range(30):
        male_weak, _, _ = locker.update(
            track_id=3,
            estimate=_make_estimate(age=30.0, std=2.5, gender_logit=-weak_female_logit, reid_seed=13),
        )
    assert male_weak.gender == "Male"
    assert male_weak.gender_confidence < 0.62
    assert math.isclose(male_weak.gender_confidence, 0.55, abs_tol=1e-6)

    # (4) Single-frame gender glitch immunity on a locked track (both moderate -1.5 and extreme -12.0)
    for track_id, glitch_logit in ((4, -1.5), (5, -12.0)):
        for _ in range(6):
            locked_est, is_locked, _ = locker.update(
                track_id=track_id,
                estimate=_make_estimate(age=28.0, std=2.5, gender_logit=3.2, reid_seed=14),
            )
        assert is_locked is True and locked_est.gender == "Female"
        after_glitch, _, _ = locker.update(
            track_id=track_id,
            estimate=_make_estimate(age=28.0, std=2.5, gender_logit=glitch_logit, reid_seed=14),
        )
        assert after_glitch.gender == "Female"

    # (5) Genuine persistent shift (8 consecutive frames of Male -3.2) recovers cleanly
    for _ in range(8):
        shifted, _, _ = locker.update(
            track_id=4,
            estimate=_make_estimate(age=28.0, std=2.5, gender_logit=-3.2, reid_seed=14),
        )
    assert shifted.gender == "Male"
    assert shifted.gender_confidence > 0.90

    # (6) Backward-compatible `gender_decay` kwarg maps to unit-gain EMA without calibration inflation
    legacy_locker = TargetLocker(gender_decay=0.95)
    assert math.isclose(legacy_locker.gender_ema_alpha, 0.05, abs_tol=1e-9)
    for _ in range(30):
        legacy_est, _, _ = legacy_locker.update(
            track_id=9,
            estimate=_make_estimate(age=30.0, std=2.5, gender_logit=weak_female_logit, reid_seed=15),
        )
    assert legacy_est.gender == "Female"
    assert legacy_est.female_probability < 0.62
    assert math.isclose(legacy_est.female_probability, 0.55, abs_tol=1e-6)

    # (7) Non-finite & conflicting constructor parameters fail fast
    for bad_kwargs in (
        {"gender_ema_alpha": float("nan")},
        {"gender_ema_alpha": float("inf")},
        {"gender_decay": float("nan")},
        {"gender_log_odds_bound": float("nan")},
        {"gender_log_odds_bound": float("inf")},
        {"range_hysteresis_years": float("nan")},
        {"range_hysteresis_years": float("inf")},
        {"lock_frames": float("nan")},
        {"lock_frames": float("inf")},
        {"lock_frames": True},
    ):
        with pytest.raises(ValueError):
            TargetLocker(**bad_kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="not both"):
        TargetLocker(gender_ema_alpha=0.40, gender_decay=0.95)
    with pytest.raises(ValueError, match="not both"):
        TargetLocker(gender_ema_alpha=float("nan"), gender_decay=0.95)

    # (8) Frame-1 corrupted age_probs_101 / reid_embedding must not poison state across subsequent valid frames
    poisoned_f1 = _make_estimate(age=28.0, std=2.5, gender_logit=2.5, reid_seed=16)
    poisoned_f1.age_probs_101 = np.full(101, np.nan, dtype=np.float32)
    poisoned_f1.reid_embedding = np.full(128, np.nan, dtype=np.float32)
    s_f1, _, _ = locker.update(track_id=10, estimate=poisoned_f1)
    assert np.all(np.isfinite(s_f1.reid_embedding))
    assert math.isfinite(s_f1.age_bracket_confidence)

    clean_f2 = _make_estimate(age=28.0, std=2.5, gender_logit=2.5, reid_seed=16)
    s_f2, _, _ = locker.update(track_id=10, estimate=clean_f2)
    assert math.isclose(s_f2.age_bracket_confidence, 1.0, abs_tol=1e-5)
    assert np.all(np.isfinite(s_f2.reid_embedding))
    assert math.isclose(float(np.linalg.norm(s_f2.reid_embedding)), 1.0, abs_tol=1e-4)

    # (9) Single-frame huge finite aleatoric_std outlier is domain-clamped and recovers cleanly
    for _ in range(5):
        locker.update(track_id=11, estimate=_make_estimate(age=28.0, std=2.5, gender_logit=3.0, reid_seed=17))
    locker.update(track_id=11, estimate=_make_estimate(age=28.0, std=500.0, gender_logit=3.0, reid_seed=17))
    for _ in range(10):
        std_rec, _, _ = locker.update(
            track_id=11, estimate=_make_estimate(age=28.0, std=2.5, gender_logit=3.0, reid_seed=17)
        )
    assert std_rec.aleatoric_std < 3.5
    assert std_rec.age_range_90[1] - std_rec.age_range_90[0] <= 18


class _FakeDetector:
    backend_name = "mock:scrfd"

    def detect(self, image_bgr: np.ndarray) -> List[FaceDetection]:
        if image_bgr is None or image_bgr.size == 0 or int(image_bgr.max()) - int(image_bgr.min()) < 4:
            return []
        lms = ARCFACE_CANONICAL_224.copy() + np.array([100.0, 80.0], dtype=np.float32)
        return [
            FaceDetection(
                bbox=BoundingBox(x1=120.0, y1=100.0, x2=300.0, y2=300.0, score=0.96),
                landmarks=lms,
                score=0.96,
                pose=HeadPose(yaw=1.2, pitch=-0.8, roll=0.3),
            )
        ]


class _FakeEstimator:
    backend_name = "mock:flagship"
    calibrator = ConformalAgeCalibrator(
        band_quantiles_90={
            "0-5": 4.3550,
            "6-17": 3.8967,
            "18-39": 2.3205,
            "40-64": 3.1245,
            "65-74": 4.5762,
            "75+": 4.1715,
        },
        global_quantile_90=3.1712,
        std_floor=0.25,
    )

    def predict_batch(self, aligned_crops_bgr, flip_tta=None):
        return [_make_estimate(age=28.0, std=2.5, gender_logit=4.2, reid_seed=7) for _ in aligned_crops_bgr]


def test_unified_pipeline_and_range_only_hud(synthetic_face_crop_224: np.ndarray) -> None:
    pipe = BiometricPipeline(detector=_FakeDetector(), estimator=_FakeEstimator())  # type: ignore[arg-type]

    # Blank frame -> fail-closed []
    assert pipe.process_image(np.zeros((480, 640, 3), dtype=np.uint8)) == []
    assert pipe.process_frame(np.zeros((480, 640, 3), dtype=np.uint8)) == []

    # Non-blank frame -> valid tracked face + range-only HUD
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    frame[80:304, 100:324] = synthetic_face_crop_224
    faces = pipe.process_frame(frame, timestamp=1.0)
    assert len(faces) == 1
    face = faces[0]
    assert face.hud_label == "22-34y | Female 99%"
    assert "28.0" not in face.hud_label

    payload = face.to_dict()
    for required_key in (
        "age_range_90",
        "age_range_label",
        "age_bracket_23",
        "gender",
        "gender_confidence",
        "age_expected",
    ):
        assert required_key in payload

    hud_img = draw_range_hud(frame, faces, fps=30.0, infer_ms=42.5, draw_landmarks=True)
    assert hud_img.shape == frame.shape and hud_img.dtype == np.uint8
    assert not np.array_equal(hud_img, frame)


def test_cli_unreadable_image_and_json_schema(tmp_path: Path, monkeypatch, capsys) -> None:
    # Patch BiometricPipeline constructor so CLI tests stay fast & hermetic
    monkeypatch.setattr(
        biometrics_cli,
        "BiometricPipeline",
        lambda **kwargs: BiometricPipeline(detector=_FakeDetector(), estimator=_FakeEstimator()),  # type: ignore[arg-type]
    )

    # 1. Missing file -> non-zero exit
    rc_missing = biometrics_cli.main([str(tmp_path / "does_not_exist.jpg")])
    assert rc_missing != 0

    # 2. Unreadable / corrupt image (`cv2.imread` returns None) -> non-zero exit!
    corrupt_img = tmp_path / "corrupt.jpg"
    corrupt_img.write_bytes(b"not-a-valid-jpeg-file")
    rc_corrupt = biometrics_cli.main([str(corrupt_img), "--json"])
    captured = capsys.readouterr()
    assert rc_corrupt != 0
    assert "Failed to decode image" in captured.err

    # 3. Valid image with `--json` and `--output`
    valid_img = tmp_path / "sample.png"
    out_img = tmp_path / "annotated.png"
    frame = np.full((480, 640, 3), 140, dtype=np.uint8)
    frame[100:260, 120:280] = 200
    assert cv2.imwrite(str(valid_img), frame)

    rc_ok = biometrics_cli.main([str(valid_img), "--json", "--output", str(out_img)])
    captured_ok = capsys.readouterr()
    assert rc_ok == 0
    assert out_img.is_file()

    parsed = json.loads(captured_ok.out)
    assert parsed["num_faces"] == 1
    f0 = parsed["faces"][0]
    assert f0["age_range_90"] == [22, 34]
    assert f0["age_bracket_23"] == "26-30"
    assert f0["gender"] == "Female"
    assert f0["gender_confidence"] > 0.98
    assert math.isclose(f0["age_expected"], 28.0, abs_tol=1e-2)


def test_hungarian_rejects_nan_and_inf_without_hanging() -> None:
    for bad in (
        np.array([[1.0, np.nan], [2.0, 3.0]], dtype=np.float64),
        np.array([[np.inf, np.inf], [1.0, 2.0]], dtype=np.float64),
        np.array([[-np.inf, 1.0], [2.0, 3.0]], dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="finite"):
            linear_sum_assignment_np(bad)


def test_bytetracker_and_target_locker_resist_non_finite_inputs() -> None:
    bt = ByteTracker(track_thresh=0.50)
    t1 = bt.update([TrackDetection(bbox=(10.0, 10.0, 100.0, 100.0), score=0.9, det_index=0)])
    assert len(t1) == 1
    # Second frame with NaN bbox and NaN score must not hang or crash Hungarian assignment
    t2 = bt.update(
        [
            TrackDetection(bbox=(float("nan"), 10.0, 100.0, 100.0), score=0.95, det_index=0),
            TrackDetection(bbox=(10.0, 10.0, 100.0, 100.0), score=float("nan"), det_index=1),
            TrackDetection(bbox=(12.0, 12.0, 102.0, 102.0), score=0.91, det_index=2),
        ]
    )
    assert len(t2) == 1 and t2[0].track_id == t1[0].track_id

    locker = TargetLocker(lock_frames=3)
    good = _make_estimate(age=28.0, std=2.5, gender_logit=3.0, reid_seed=1)
    s1, _, n1 = locker.update(1, good)
    assert n1 == 1 and math.isclose(s1.age_expected, 28.0, abs_tol=1e-5)

    # Corrupted mid-track NaN measurement must NOT poison existing locked state
    poisoned = _make_estimate(age=28.0, std=2.5, gender_logit=3.0, reid_seed=1)
    poisoned.age_expected = float("nan")
    poisoned.aleatoric_std = float("nan")
    poisoned.gender_logit = float("nan")
    s2, _, n2 = locker.update(1, poisoned)
    assert n2 == 1
    assert math.isfinite(s2.age_expected) and math.isclose(s2.age_expected, 28.0, abs_tol=1e-5)
    assert math.isfinite(s2.gender_logit) and s2.gender == "Female"


def test_pipeline_preserves_target_locker_across_brief_occlusion(synthetic_face_crop_224: np.ndarray) -> None:
    class _ToggleDetector(_FakeDetector):
        enabled = True

        def detect(self, image_bgr: np.ndarray) -> List[FaceDetection]:
            if not self.enabled:
                return []
            return super().detect(image_bgr)

    det = _ToggleDetector()
    pipe = BiometricPipeline(detector=det, estimator=_FakeEstimator())  # type: ignore[arg-type]
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    frame[80:304, 100:324] = synthetic_face_crop_224

    # Build locked track over 6 consecutive frames
    for i in range(6):
        faces = pipe.process_frame(frame, timestamp=float(i) * 0.033)
    assert len(faces) == 1
    orig_id = faces[0].track_id
    assert faces[0].frames_observed == 6 and faces[0].is_locked is True

    # Brief 2-frame full occlusion -> ByteTracker moves track to lost_tracks
    det.enabled = False
    assert pipe.process_frame(frame, timestamp=0.25) == []
    assert pipe.process_frame(frame, timestamp=0.30) == []

    # Subject reappears -> Re-ID recovers track_id AND TargetLocker preserves locked history!
    det.enabled = True
    recovered = pipe.process_frame(frame, timestamp=0.35)
    assert len(recovered) == 1
    assert recovered[0].track_id == orig_id
    assert recovered[0].frames_observed == 7
    assert recovered[0].is_locked is True


def test_async_pipeline_reset_is_race_free_and_drops_stale_frames(synthetic_face_crop_224: np.ndarray) -> None:
    class _SlowEstimator(_FakeEstimator):
        def predict_batch(self, aligned_crops_bgr, flip_tta=None):
            time.sleep(0.04)
            return super().predict_batch(aligned_crops_bgr, flip_tta=flip_tta)

    pipe = BiometricPipeline(detector=_FakeDetector(), estimator=_SlowEstimator())  # type: ignore[arg-type]
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    frame[80:304, 100:324] = synthetic_face_crop_224

    with AsyncBiometricPipeline(pipe) as runner:
        # Submit frame, reset while worker is mid-inference, verify pre-reset frame NEVER resurrects
        runner.submit(frame, timestamp=1.0)
        time.sleep(0.01)
        runner.reset_tracking()
        time.sleep(0.08)
        faces_after_reset, _ = runner.latest()
        assert faces_after_reset == []
        assert runner.last_error is None

        # Concurrent submit + reset stress
        for k in range(10):
            runner.submit(frame, timestamp=2.0 + k * 0.02)
            if k % 3 == 0:
                runner.reset_tracking()
        # Final submission should complete cleanly with zero worker errors
        runner.submit(frame, timestamp=5.0)
        deadline = time.monotonic() + 2.0
        got_faces = []
        while time.monotonic() < deadline:
            got_faces, _ = runner.latest()
            if got_faces:
                break
            time.sleep(0.01)
        assert runner.last_error is None
        assert len(got_faces) == 1
        assert got_faces[0].hud_label == "22-34y | Female 99%"


def test_cli_video_unicode_and_run_client_error_paths(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        biometrics_cli,
        "BiometricPipeline",
        lambda **kwargs: BiometricPipeline(detector=_FakeDetector(), estimator=_FakeEstimator()),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        run_client,
        "BiometricPipeline",
        lambda **kwargs: BiometricPipeline(detector=_FakeDetector(), estimator=_FakeEstimator()),  # type: ignore[arg-type]
    )

    # 1. Unicode / Vietnamese image path round-trip via CLI
    uni_in = tmp_path / "ảnh_khuôn_mặt.png"
    uni_out = tmp_path / "kết_quả_hud.png"
    img = np.full((240, 320, 3), 140, dtype=np.uint8)
    img[60:180, 80:200] = 210
    ok, enc = cv2.imencode(".png", img)
    assert ok
    uni_in.write_bytes(enc.tobytes())
    assert biometrics_cli.main([str(uni_in), "--output", str(uni_out), "--json"]) == 0
    assert uni_out.is_file() and uni_out.stat().st_size > 0
    capsys.readouterr()

    # 2. Synthetic MP4 video round-trip via CLI (`--output`, `--json`, `--max-frames`)
    vid_in = tmp_path / "clip.mp4"
    vid_out = tmp_path / "annotated.mp4"
    writer = cv2.VideoWriter(str(vid_in), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    assert writer.isOpened()
    for k in range(5):
        frame = np.full((240, 320, 3), 60 + k * 25, dtype=np.uint8)
        frame[40:180, 60:200] = 220
        writer.write(frame)
    writer.release()

    assert biometrics_cli.main([str(vid_in), "--output", str(vid_out), "--max-frames", "4", "--json"]) == 0
    vid_json = json.loads(capsys.readouterr().out)
    assert vid_json["frames_processed"] == 4
    assert vid_out.is_file() and vid_out.stat().st_size > 0

    # 3. CLI rejects `--max-frames 0` and directory as `--output` for video
    assert biometrics_cli.main([str(vid_in), "--max-frames", "0"]) != 0
    existing_dir = tmp_path / "out_dir"
    existing_dir.mkdir()
    assert biometrics_cli.main([str(vid_in), "--output", str(existing_dir)]) != 0
    capsys.readouterr()

    # 4. `run_client.py` headless video processing & fail-closed on corrupt video / `--max-frames 0`
    assert run_client.main(["--source", str(vid_in), "--no-display", "--max-frames", "3"]) == 0
    assert run_client.main(["--source", str(vid_in), "--no-display", "--max-frames", "0"]) != 0
    corrupt_vid = tmp_path / "corrupt.mp4"
    corrupt_vid.write_bytes(b"corrupt-mp4-bytes")
    assert run_client.main(["--source", str(corrupt_vid), "--no-display"]) != 0
