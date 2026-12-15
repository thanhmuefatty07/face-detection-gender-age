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
from src.biometrics.pipeline import (
    _AGE_MODE_HUD_NAMES,
    AsyncBiometricPipeline,
    BiometricPipeline,
    draw_range_hud,
)
from src.biometrics.tracker import (
    ByteTracker,
    STrack,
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
    assert face.hud_label == "27-29y | Female 99%"
    assert face.estimate is not None
    assert face.estimate.age_range_tight == (27, 29)
    assert face.estimate.age_range_90 == (22, 34)
    assert face.estimate.hud_label("conformal90") == "22-34y | Female 99%"
    assert face.estimate.hud_label("bracket") == "26-30y | Female 99%"
    assert "28.0" not in face.hud_label

    payload = face.to_dict()
    for required_key in (
        "age_range_tight",
        "age_range_90",
        "age_range_label",
        "age_display_mode",
        "age_bracket_23",
        "gender",
        "gender_confidence",
        "age_expected",
    ):
        assert required_key in payload

    hud_img = draw_range_hud(frame, faces, fps=30.0, infer_ms=42.5, draw_landmarks=True, age_mode="tight", mirrored=True)
    assert hud_img.shape == frame.shape and hud_img.dtype == np.uint8
    assert not np.array_equal(hud_img, frame)

    # Explicit conformal90 mode preserves classic Conformal-90 HUD string
    pipe_c90 = BiometricPipeline(detector=_FakeDetector(), estimator=_FakeEstimator(), age_mode="conformal90")  # type: ignore[arg-type]
    c90_faces = pipe_c90.process_frame(frame, timestamp=1.0)
    assert len(c90_faces) == 1 and c90_faces[0].hud_label == "22-34y | Female 99%"


def test_cli_unreadable_image_and_json_schema(tmp_path: Path, monkeypatch, capsys) -> None:
    # Patch BiometricPipeline constructor so CLI tests stay fast & hermetic
    monkeypatch.setattr(
        biometrics_cli,
        "BiometricPipeline",
        lambda **kwargs: BiometricPipeline(
            detector=_FakeDetector(),
            estimator=_FakeEstimator(),
            age_mode=kwargs.get("age_mode", "tight"),
        ),  # type: ignore[arg-type]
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
        assert got_faces[0].hud_label == "27-29y | Female 99%"
        assert got_faces[0].estimate is not None
        assert got_faces[0].estimate.hud_label("conformal90") == "22-34y | Female 99%"


def test_cli_video_unicode_and_run_client_error_paths(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        biometrics_cli,
        "BiometricPipeline",
        lambda **kwargs: BiometricPipeline(
            detector=_FakeDetector(),
            estimator=_FakeEstimator(),
            age_mode=kwargs.get("age_mode", "tight"),
        ),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        run_client,
        "BiometricPipeline",
        lambda **kwargs: BiometricPipeline(
            detector=_FakeDetector(),
            estimator=_FakeEstimator(),
            age_mode=kwargs.get("age_mode", "tight"),
        ),  # type: ignore[arg-type]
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


def test_target_locker_gender_anti_jitter_hysteresis_and_pct_deadband() -> None:
    locker = TargetLocker(
        lock_frames=4,
        gender_ema_alpha=0.25,
        gender_hysteresis_logit=0.35,
        gender_pct_hysteresis=3.0,
    )

    # 1. Oscillation around P=0.50 (within +/-0.35 logit deadband) must NOT flip gender label
    labels = []
    for step, logit in enumerate((0.20, -0.25, 0.15, -0.28, 0.10, -0.20, 0.18, -0.22), start=1):
        est, _, n_obs = locker.update(track_id=1, estimate=_make_estimate(age=28.0, std=2.5, gender_logit=logit))
        assert n_obs == step
        labels.append(est.gender)
        assert 0.0 < est.female_probability < 1.0
        assert 0.5 <= est.gender_confidence <= 1.0
    assert set(labels) == {"Female"}

    # 2. HUD gender percentage deadband (+/-3%) suppresses 94% -> 96% -> 93% flicker while JSON stays raw
    #    logit(0.94) ~= 2.7515, logit(0.96) ~= 3.178, logit(0.925) ~= 2.512
    est0, _, _ = locker.update(track_id=2, estimate=_make_estimate(age=28.0, std=2.5, gender_logit=2.7515))
    assert est0.hud_gender_pct == 94
    pcts = [est0.hud_gender_pct]
    raw_confs = [est0.gender_confidence]
    for logit in (3.18, 2.51, 3.10, 2.55, 3.05):
        est_k, _, _ = locker.update(track_id=2, estimate=_make_estimate(age=28.0, std=2.5, gender_logit=logit))
        pcts.append(est_k.hud_gender_pct)
        raw_confs.append(est_k.gender_confidence)
    assert set(pcts) == {94}
    assert len({round(c, 4) for c in raw_confs}) > 1  # JSON float stays live & calibrated

    # Large genuine confidence rise to ~99% (>= 3% delta) updates HUD percentage cleanly
    for _ in range(12):
        est_hi, _, _ = locker.update(track_id=2, estimate=_make_estimate(age=28.0, std=2.5, gender_logit=5.0))
    assert est_hi.hud_gender_pct is not None and est_hi.hud_gender_pct >= 98

    # 3. Genuine persistent shift to Male (-3.2 logit x 10) flips label cleanly and refreshes HUD pct
    for _ in range(10):
        est_m, _, _ = locker.update(track_id=2, estimate=_make_estimate(age=28.0, std=2.5, gender_logit=-3.2))
    assert est_m.gender == "Male"
    assert est_m.hud_gender_pct is not None and est_m.hud_gender_pct >= 80


def test_target_locker_age_hysteresis_all_modes_and_geometric_quality_weighting() -> None:
    locker = TargetLocker(
        lock_frames=4,
        age_ema_alpha=0.16,
        range_hysteresis_years=0.85,
        bracket_hysteresis_years=0.50,
    )

    # 1. Bracket boundary deadband around 25.5 (22-25 vs 26-30): micro oscillations never flicker
    init, _, _ = locker.update(track_id=1, estimate=_make_estimate(age=25.3, std=2.5, gender_logit=3.0))
    assert init.age_bracket_23 == "22-25"
    brackets = [init.age_bracket_23]
    tight_ranges = [init.age_range_tight]
    for age_val in (25.8, 25.4, 25.9, 25.3, 25.85):
        s, _, _ = locker.update(track_id=1, estimate=_make_estimate(age=age_val, std=2.5, gender_logit=3.0))
        brackets.append(s.age_bracket_23)
        tight_ranges.append(s.age_range_tight)
        assert s.age_range_tight is not None
        assert s.age_range_tight[1] - s.age_range_tight[0] >= 2
        assert s.age_range_90[0] <= s.age_range_tight[0] <= s.age_range_tight[1] <= s.age_range_90[1]
    assert set(brackets) == {"22-25"}
    assert len(set(tight_ranges)) == 1

    # Genuine shift to 28.0 switches bracket cleanly to "26-30"
    for _ in range(15):
        s_shift, _, _ = locker.update(track_id=1, estimate=_make_estimate(age=28.0, std=2.5, gender_logit=3.0))
    assert s_shift.age_bracket_23 == "26-30"

    # 2. Geometric-only quality weighting (pose yaw=40 deg & low det_score attenuate bad frames)
    q_frontal = TargetLocker._compute_quality_weight(det_score=0.95, pose=HeadPose(yaw=2.0, pitch=1.0, roll=0.5))
    q_turned = TargetLocker._compute_quality_weight(det_score=0.45, pose=HeadPose(yaw=40.0, pitch=5.0, roll=2.0))
    assert math.isclose(q_frontal, 1.0, abs_tol=1e-6)
    assert 0.18 <= q_turned <= 0.30

    for tid in (10, 11):
        for _ in range(6):
            locker.update(
                track_id=tid,
                estimate=_make_estimate(age=28.0, std=2.5, gender_logit=3.0),
                det_score=0.95,
                pose=HeadPose(yaw=0.0, pitch=0.0, roll=0.0),
            )
    s_good, _, _ = locker.update(
        track_id=10,
        estimate=_make_estimate(age=44.0, std=2.5, gender_logit=3.0),
        det_score=0.95,
        pose=HeadPose(yaw=0.0, pitch=0.0, roll=0.0),
    )
    s_bad, _, _ = locker.update(
        track_id=11,
        estimate=_make_estimate(age=44.0, std=2.5, gender_logit=3.0),
        det_score=0.40,
        pose=HeadPose(yaw=42.0, pitch=10.0, roll=5.0),
    )
    assert abs(s_bad.age_expected - 28.0) < 0.35 * abs(s_good.age_expected - 28.0)

    # 3. Sharp distributions expanded by tight_min_width must preserve full hysteresis deadband (zero flicker)
    sharp_l2 = TargetLocker(age_ema_alpha=1.0, range_hysteresis_years=0.85, tight_min_width=2)
    seq_w2 = [sharp_l2.update(1, _make_estimate(age=a, std=2.5, gender_logit=3.0))[0].age_range_tight for a in (28.0, 28.7, 28.3, 28.7, 28.3)]
    assert len(set(seq_w2)) == 1 and seq_w2[0] == (27, 29)

    sharp_l4 = TargetLocker(age_ema_alpha=1.0, range_hysteresis_years=0.85, tight_min_width=4)
    seq_w4 = [sharp_l4.update(1, _make_estimate(age=a, std=2.5, gender_logit=3.0))[0].age_range_tight for a in (28.0, 28.6, 28.4, 28.6, 28.4)]
    assert len(set(seq_w4)) == 1 and seq_w4[0] == (26, 30)

    # Non-finite gender_confidence on BiometricEstimate.hud_label() degrades safely instead of crashing
    nan_conf_est = _make_estimate(age=28.0, std=2.5, gender_logit=3.0)
    nan_conf_est.gender_confidence = float("nan")
    nan_conf_est.hud_gender_pct = None
    assert nan_conf_est.hud_label("conformal90").endswith("50%")


def test_bytetracker_tier2_low_score_uses_cached_estimate_and_zero_ghost_boxes(
    synthetic_face_crop_224: np.ndarray,
) -> None:
    class _Tier2Detector:
        backend_name = "mock:scrfd-tier2"

        def __init__(self) -> None:
            self.score = 0.94
            self.enabled = True
            self.seen_thresholds: list[float | None] = []

        def detect(
            self,
            image_bgr: np.ndarray,
            conf_threshold: float | None = None,
            max_faces: int | None = None,
        ) -> List[FaceDetection]:
            self.seen_thresholds.append(conf_threshold)
            if not self.enabled:
                return []
            if conf_threshold is not None and self.score < conf_threshold:
                return []
            lms = ARCFACE_CANONICAL_224.copy() + np.array([100.0, 80.0], dtype=np.float32)
            return [
                FaceDetection(
                    bbox=BoundingBox(x1=120.0, y1=100.0, x2=300.0, y2=300.0, score=self.score),
                    landmarks=lms,
                    score=self.score,
                    pose=HeadPose(yaw=1.0, pitch=0.0, roll=0.0),
                )
            ]

    class _CountingEstimator(_FakeEstimator):
        def __init__(self) -> None:
            self.calls = 0

        def predict_batch(self, aligned_crops_bgr, flip_tta=None):
            self.calls += 1
            return super().predict_batch(aligned_crops_bgr, flip_tta=flip_tta)

    det = _Tier2Detector()
    est = _CountingEstimator()
    pipe = BiometricPipeline(detector=det, estimator=est, conf_threshold=0.50)  # type: ignore[arg-type]

    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    frame[80:304, 100:324] = synthetic_face_crop_224

    # 1. Build locked track over 5 high-score frames
    for i in range(5):
        faces = pipe.process_frame(frame, timestamp=float(i) * 0.033)
    assert len(faces) == 1
    tid = faces[0].track_id
    assert faces[0].frames_observed == 5 and faces[0].is_locked is True
    assert est.calls == 5

    # 2. Brief blur lowers detector score to 0.32 (between low_thresh=0.20 and conf_threshold=0.50)
    #    -> Tier-2 keeps track via IoU, skips Flagship estimator (0 wasted CPU!), and preserves exact frames_observed
    det.score = 0.32
    f_t2_1 = pipe.process_frame(frame, timestamp=0.20)
    f_t2_2 = pipe.process_frame(frame, timestamp=0.24)
    assert det.seen_thresholds[-1] == pytest.approx(0.20)
    assert est.calls == 5  # ZERO Flagship calls on blurry Tier-2 frames!
    assert len(f_t2_1) == 1 and f_t2_1[0].track_id == tid
    assert len(f_t2_2) == 1 and f_t2_2[0].track_id == tid
    assert f_t2_2[0].frames_observed == 5 and f_t2_2[0].is_locked is True

    # 3. Face leaves camera -> immediate fail-closed [] (ZERO ghost boxes!)
    det.enabled = False
    assert pipe.process_frame(frame, timestamp=0.28) == []


def test_strack_reanchors_kalman_and_ema_on_lost_recovery() -> None:
    trk = STrack(track_id=1, bbox=(50.0, 50.0, 150.0, 150.0), score=0.95)
    # Simulate rightward velocity then LOST for 4 frames
    trk.predict()
    trk.update(TrackDetection(bbox=(70.0, 50.0, 170.0, 150.0), score=0.94))
    trk.mark_lost()
    for _ in range(4):
        trk.predict()

    # Recover at a distant position -> bbox & Kalman must snap immediately with zero trailing lag
    target_box = (420.0, 210.0, 540.0, 350.0)
    trk.update(TrackDetection(bbox=target_box, score=0.92, det_index=0))
    for got, exp in zip(trk.bbox, target_box, strict=True):
        assert math.isclose(got, exp, abs_tol=1e-4)
    assert np.allclose(trk.kalman.x[4:], 0.0, atol=1e-6)


def test_live_age_mode_switching_hud_finite_guards_and_async_error_propagation(
    synthetic_face_crop_224: np.ndarray,
) -> None:
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    frame[80:304, 100:324] = synthetic_face_crop_224

    pipe = BiometricPipeline(detector=_FakeDetector(), estimator=_FakeEstimator())  # type: ignore[arg-type]
    faces = pipe.process_frame(frame, timestamp=1.0)
    assert len(faces) == 1

    # 1. Live mode cycling across all 3 modes without resetting locks
    for mode in ("tight", "bracket", "conformal90"):
        rendered = draw_range_hud(frame, faces, fps=29.8, infer_ms=105.0, age_mode=mode, mirrored=True)
        assert rendered.shape == frame.shape and not np.array_equal(rendered, frame)
    assert pipe.locker.get_cached(faces[0].track_id) is not None

    # 2. Non-finite bbox / NaN landmarks in draw_range_hud never crash
    bad_face = faces[0]
    nan_face = type(bad_face)(
        track_id=99,
        bbox=BoundingBox(x1=float("nan"), y1=10.0, x2=100.0, y2=100.0),
        landmarks=np.full((5, 2), np.nan, dtype=np.float32),
        score=0.9,
        pose=HeadPose(0.0, 0.0, 0.0),
        estimate=bad_face.estimate,
    )
    out_safe = draw_range_hud(frame, [nan_face], fps=float("nan"), draw_landmarks=True)
    assert out_safe.shape == frame.shape

    # 3. Frame-1 non-finite estimate in process_frame is skipped safely instead of crashing
    class _NanEstimator(_FakeEstimator):
        def predict_batch(self, aligned_crops_bgr, flip_tta=None):
            bad = _make_estimate(age=28.0, std=2.5, gender_logit=3.0)
            bad.age_expected = float("nan")
            return [bad for _ in aligned_crops_bgr]

    pipe_nan = BiometricPipeline(detector=_FakeDetector(), estimator=_NanEstimator())  # type: ignore[arg-type]
    assert pipe_nan.process_frame(frame, timestamp=1.0) == []
    assert pipe_nan.process_image(frame) == []

    # 4. AsyncBiometricPipeline handles None / post-close submit safely & propagates/clears last_error
    class _FlakyEstimator(_FakeEstimator):
        should_fail = True

        def predict_batch(self, aligned_crops_bgr, flip_tta=None):
            if self.should_fail:
                raise RuntimeError("boom-worker")
            return super().predict_batch(aligned_crops_bgr, flip_tta=flip_tta)

    flaky = _FlakyEstimator()
    pipe_flaky = BiometricPipeline(detector=_FakeDetector(), estimator=flaky)  # type: ignore[arg-type]
    with AsyncBiometricPipeline(pipe_flaky) as runner:
        runner.submit(None)  # type: ignore[arg-type]
        runner.submit(frame, timestamp=1.0)
        deadline = time.monotonic() + 2.0
        while runner.last_error is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert isinstance(runner.last_error, RuntimeError)
        assert "boom-worker" in str(runner.last_error)

        # Recover cleanly -> last_error clears
        flaky.should_fail = False
        runner.submit(frame, timestamp=2.0)
        deadline = time.monotonic() + 2.0
        while runner.last_error is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert runner.last_error is None
    # Submit after close() must be a safe no-op
    runner.submit(frame, timestamp=3.0)


def test_cli_upfront_validation_nan_fps_and_overwrite_protection(tmp_path: Path, monkeypatch, capsys) -> None:
    instantiated = {"count": 0}

    def _spy_pipeline(**kwargs):
        instantiated["count"] += 1
        return BiometricPipeline(
            detector=_FakeDetector(),
            estimator=_FakeEstimator(),
            age_mode=kwargs.get("age_mode", "tight"),
        )  # type: ignore[arg-type]

    monkeypatch.setattr(biometrics_cli, "BiometricPipeline", _spy_pipeline)

    img_p = tmp_path / "face.png"
    img = np.full((240, 320, 3), 140, dtype=np.uint8)
    img[60:180, 80:200] = 210
    assert cv2.imwrite(str(img_p), img)

    # 1. All invalid flags & destructive outputs MUST fail BEFORE BiometricPipeline loads
    assert biometrics_cli.main([str(img_p), "--image", str(img_p)]) == 2
    assert biometrics_cli.main([str(img_p), "--conf", "1.5"]) == 2
    assert biometrics_cli.main([str(img_p), "--conf", "nan"]) == 2
    assert biometrics_cli.main([str(img_p), "--min-face", "0"]) == 2
    assert biometrics_cli.main([str(img_p), "--max-targets", "0"]) == 2
    assert biometrics_cli.main([str(img_p), "--max-frames", "0"]) == 2
    assert biometrics_cli.main([str(img_p), "--output", str(img_p)]) == 2  # Same-file overwrite blocked!

    # Folder input with existing regular file as --output blocked upfront
    folder = tmp_path / "img_dir"
    folder.mkdir()
    assert cv2.imwrite(str(folder / "a.png"), img)
    assert biometrics_cli.main([str(folder), "--output", str(img_p)]) == 2
    assert biometrics_cli.main([str(folder), "--output", str(folder)]) == 2  # Same-dir overwrite blocked!
    assert instantiated["count"] == 0  # NEVER loaded 387 MiB Flagship!
    capsys.readouterr()

    # 2. _process_video handles CAP_PROP_FPS = NaN cleanly and respects collect_frames=False
    class _NanFpsCapture:
        def __init__(self, _path: str) -> None:
            self._n = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FPS:
                return float("nan")
            return 0.0

        def read(self):
            if self._n >= 2:
                return False, None
            self._n += 1
            return True, img.copy()

        def release(self) -> None:
            pass

    monkeypatch.setattr(biometrics_cli.cv2, "VideoCapture", _NanFpsCapture)
    pipe = _spy_pipeline()
    rec_json = biometrics_cli._process_video(pipe, tmp_path / "fake.mp4", collect_frames=True)
    assert rec_json["frames_processed"] == 2
    assert len(rec_json["frames"]) == 2
    # Must serialize strictly under allow_nan=False
    dumped = json.dumps(rec_json, allow_nan=False)
    assert "NaN" not in dumped

    rec_human = biometrics_cli._process_video(pipe, tmp_path / "fake.mp4", collect_frames=False)
    assert rec_human["frames_processed"] == 2
    assert rec_human["frames"] == []
    assert rec_human["total_face_observations"] == 2

    # 3. _read_image_bgr enforces 64 MiB fallback cap (mocked cap to keep test instant)
    oversized = tmp_path / "oversized.png"
    oversized.write_bytes(b"not-a-valid-png-payload-1234567890")
    monkeypatch.setattr(biometrics_cli, "_MAX_IMAGE_FALLBACK_BYTES", 8)
    assert biometrics_cli._read_image_bgr(oversized) is None

    # 4. _write_image_bgr & _assert_safe_output_path refuse symlinks/junctions at direct AND ancestor depths
    out_link = tmp_path / "sym_out.png"
    monkeypatch.setattr(biometrics_cli, "is_symlink_or_junction", lambda p: p == out_link)
    with pytest.raises(OSError, match="symlink|junction"):
        biometrics_cli._write_image_bgr(out_link, img)

    anc_link = tmp_path / "anc_sym_dir"
    anc_nested_out = anc_link / "nested" / "out.png"
    monkeypatch.setattr(biometrics_cli, "is_symlink_or_junction", lambda p: p == anc_link)
    with pytest.raises(OSError, match="symlink|junction"):
        biometrics_cli._assert_safe_output_path(anc_nested_out, is_dir_output=False)

    # Benign relative parent path without symlinks remains permitted
    monkeypatch.setattr(biometrics_cli, "is_symlink_or_junction", lambda _p: False)
    biometrics_cli._assert_safe_output_path(tmp_path / "sub" / ".." / "clean_out.png", is_dir_output=False)


def test_run_client_mirror_policy_ssrf_guards_and_fail_fast(tmp_path: Path, monkeypatch, capsys) -> None:
    # 1. Auto-mirror defaults ON for live webcams (int), OFF for video files (str), overridden by flags
    assert run_client._resolve_mirror(None, 0) is True
    assert run_client._resolve_mirror(None, "clip.mp4") is False
    assert run_client._resolve_mirror(False, 0) is False
    assert run_client._resolve_mirror(True, "clip.mp4") is True

    # 2. All dangerous/malformed sources & invalid flags fail fast BEFORE capture open OR model load
    loaded = {"count": 0}
    opened = {"count": 0}
    monkeypatch.setattr(
        run_client,
        "BiometricPipeline",
        lambda **kwargs: (loaded.__setitem__("count", loaded["count"] + 1), None)[1],
    )
    monkeypatch.setattr(
        run_client,
        "_open_capture",
        lambda _src: (opened.__setitem__("count", opened["count"] + 1), (cv2.VideoCapture(), None))[1],
    )

    bad_sources = [
        "-1",
        "video.mp4\x00.txt",
        "file:///etc/passwd",
        "concat:a.mp4|b.mp4",
        "subfile://offset/a.mp4",
        "pipe:0",
        "videotestsrc ! videoconvert ! appsink",
        "rtsp://127.0.0.1:554/stream",
        "http://169.254.169.254/latest/meta-data",
        "https://example.com/live.m3u8",
        str(tmp_path / "nonexistent_video.mp4"),
    ]
    for bad_src in bad_sources:
        rc = run_client.main(["--source", bad_src, "--no-display"])
        assert rc != 0, f"Expected non-zero exit for dangerous source {bad_src!r}"

    for bad_argv in (
        ["--source", "0", "--conf", "0.0", "--no-display"],
        ["--source", "0", "--conf", "1.5", "--no-display"],
        ["--source", "0", "--conf", "nan", "--no-display"],
        ["--source", "0", "--min-face", "0", "--no-display"],
        ["--source", "0", "--max-targets", "0", "--no-display"],
        ["--source", "0", "--models-dir", "bad\x00dir", "--no-display"],
    ):
        assert run_client.main(bad_argv) == 2

    assert opened["count"] == 0, "Capture must NEVER be opened before validating flags and source!"
    assert loaded["count"] == 0, "Model must NEVER be loaded before validating flags and source!"
    capsys.readouterr()

    # 3. Network stream is explicitly allowed ONLY when --allow-network-source is set
    assert (
        run_client._parse_source("rtsp://cam.example.com/stream", allow_network_source=True)
        == "rtsp://cam.example.com/stream"
    )

    # 4. run_client.main propagates AsyncBiometricPipeline.last_error with exit code 1
    class _StubCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, np.full((120, 160, 3), 120, dtype=np.uint8)

        def release(self) -> None:
            pass

    class _ErrorAsyncRunner:
        def __init__(self, _pipeline) -> None:
            self.last_error = RuntimeError("worker-crash-test")

        def submit(self, _frame, timestamp=None) -> None:
            pass

        def latest(self):
            return [], 0.0

        def close(self) -> None:
            pass

    monkeypatch.setattr(run_client, "_open_capture", lambda _src: (_StubCap(), None))
    monkeypatch.setattr(
        run_client,
        "BiometricPipeline",
        lambda **kwargs: BiometricPipeline(
            detector=_FakeDetector(),
            estimator=_FakeEstimator(),
            age_mode=kwargs.get("age_mode", "tight"),
        ),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(run_client, "AsyncBiometricPipeline", _ErrorAsyncRunner)
    monkeypatch.setattr(run_client.cv2, "namedWindow", lambda *a, **kw: None)
    monkeypatch.setattr(run_client.cv2, "destroyAllWindows", lambda *a, **kw: None)
    rc_err = run_client.main(["--source", "0"])
    assert rc_err == 1
    err_out = capsys.readouterr().err
    assert "worker-crash-test" in err_out

    # 5. Final-frame worker crash (occurs during close() after --max-frames 1) MUST also exit 1
    class _LateErrorAsyncRunner:
        def __init__(self, _pipeline) -> None:
            self.last_error = None

        def submit(self, _frame, timestamp=None) -> None:
            pass

        def latest(self):
            return [], 0.0

        def close(self) -> None:
            self.last_error = RuntimeError("final-frame-worker-crash")

    monkeypatch.setattr(run_client, "AsyncBiometricPipeline", _LateErrorAsyncRunner)
    monkeypatch.setattr(run_client.cv2, "imshow", lambda *a, **kw: None)
    monkeypatch.setattr(run_client.cv2, "waitKey", lambda *_a: -1)
    monkeypatch.setattr(run_client.cv2, "getWindowProperty", lambda *a, **kw: 1)
    rc_late = run_client.main(["--source", "0", "--max-frames", "1"])
    assert rc_late == 1
    assert "final-frame-worker-crash" in capsys.readouterr().err


def _make_gaussian_estimate(
    age: float,
    prob_std: float,
    aleatoric_std: float = 3.5,
    gender_logit: float = 3.0,
    reid_seed: int = 1,
) -> BiometricEstimate:
    est = _make_estimate(age=age, std=aleatoric_std, gender_logit=gender_logit, reid_seed=reid_seed)
    bins = np.arange(101, dtype=np.float64)
    g = np.exp(-0.5 * ((bins - age) / max(0.25, prob_std)) ** 2)
    est.age_probs_101 = (g / g.sum()).astype(np.float32)
    return est


def test_target_locker_tight_max_width_5_transition_mixture_and_post_latch_hysteresis() -> None:
    assert _AGE_MODE_HUD_NAMES["tight"] == "Tight <=5y"

    # 1. Rapid age transition (22 -> 38): EMA blends probs_101 into a wide bimodal mixture,
    #    yet age_range_tight MUST remain strictly <= 5y and inside Conformal-90 on EVERY frame!
    locker = TargetLocker(lock_frames=4, age_ema_alpha=0.18, range_hysteresis_years=0.85)
    for _ in range(8):
        s, _, _ = locker.update(1, _make_gaussian_estimate(age=22.0, prob_std=3.0, aleatoric_std=3.5))
        assert s.age_range_tight is not None
        assert 2 <= (s.age_range_tight[1] - s.age_range_tight[0]) <= 5
        assert s.age_range_90[0] <= s.age_range_tight[0] <= s.age_range_tight[1] <= s.age_range_90[1]

    for _ in range(30):
        s, _, _ = locker.update(1, _make_gaussian_estimate(age=38.0, prob_std=3.0, aleatoric_std=4.5))
        assert s.age_range_tight is not None
        assert 2 <= (s.age_range_tight[1] - s.age_range_tight[0]) <= 5
        assert s.age_range_90[0] <= s.age_range_tight[0] <= s.age_range_tight[1] <= s.age_range_90[1]
    assert s.age_range_tight[0] >= 34 and s.age_range_tight[1] <= 42

    # 2. Post-latch asymmetric hysteresis skew (upward AND downward):
    #    When one endpoint crosses deadband BEFORE the other (e.g. sharp (25, 29) -> blurry (26, 31)
    #    where raw_t_lo=26.0 stays inside 1.35 deadband of 25 while raw_t_hi=31.0 jumps to 31),
    #    post-latch _enforce_max_width MUST prevent width from ever exceeding 5y!
    skew_locker = TargetLocker(
        age_ema_alpha=1.0,
        std_ema_alpha=1.0,
        range_hysteresis_years=0.85,
        tight_min_width=2,
        tight_max_width=5,
    )
    # Upward asymmetric skew: sharp (25, 29) -> blurry age=28.5 (cand=(26, 31); without cap -> (25, 31) = 6y!)
    s_up0, _, _ = skew_locker.update(20, _make_gaussian_estimate(age=27.0, prob_std=2.5, aleatoric_std=6.0))
    assert s_up0.age_range_tight == (25, 29)
    s_up1, _, _ = skew_locker.update(20, _make_gaussian_estimate(age=28.5, prob_std=8.0, aleatoric_std=6.0))
    assert s_up1.age_range_tight == (26, 31)
    assert (s_up1.age_range_tight[1] - s_up1.age_range_tight[0]) == 5

    # Downward asymmetric skew: sharp (25, 29) -> blurry age=25.5 (cand=(23, 28); without cap -> (23, 29) = 6y!)
    s_dn0, _, _ = skew_locker.update(21, _make_gaussian_estimate(age=27.0, prob_std=2.5, aleatoric_std=6.0))
    assert s_dn0.age_range_tight == (25, 29)
    s_dn1, _, _ = skew_locker.update(21, _make_gaussian_estimate(age=25.5, prob_std=8.0, aleatoric_std=6.0))
    assert s_dn1.age_range_tight == (23, 28)
    assert (s_dn1.age_range_tight[1] - s_dn1.age_range_tight[0]) == 5

    # Extreme upward skew from width-2 (27, 29) -> blurry age=30.8 (raw_t_lo=28.3 < 27+1.35, raw_t_hi=33.3 -> 33!)
    s_ex0, _, _ = skew_locker.update(22, _make_gaussian_estimate(age=28.0, prob_std=0.5, aleatoric_std=6.0))
    assert s_ex0.age_range_tight == (27, 29)
    s_ex1, _, _ = skew_locker.update(22, _make_gaussian_estimate(age=30.8, prob_std=8.0, aleatoric_std=6.0))
    assert s_ex1.age_range_tight == (28, 33)

    # Start latched at a 5y window around 27.5 -> (25, 30) and sweep fine increments both ways
    s0, _, _ = skew_locker.update(2, _make_gaussian_estimate(age=27.5, prob_std=8.0, aleatoric_std=6.0))
    assert s0.age_range_tight == (25, 30)

    # Slowly step upward in fine 0.15y increments so one endpoint hits deadband ahead of the other
    for step in range(1, 35):
        target_age = 27.5 + step * 0.15
        sk, _, _ = skew_locker.update(2, _make_gaussian_estimate(age=target_age, prob_std=8.0, aleatoric_std=6.0))
        assert sk.age_range_tight is not None
        assert (sk.age_range_tight[1] - sk.age_range_tight[0]) <= 5
        assert sk.age_range_90[0] <= sk.age_range_tight[0] <= sk.age_range_tight[1] <= sk.age_range_90[1]

    # Step downward symmetrically
    for step in range(1, 35):
        target_age = 32.6 - step * 0.15
        sk, _, _ = skew_locker.update(2, _make_gaussian_estimate(age=target_age, prob_std=8.0, aleatoric_std=6.0))
        assert sk.age_range_tight is not None
        assert (sk.age_range_tight[1] - sk.age_range_tight[0]) <= 5
        assert sk.age_range_90[0] <= sk.age_range_tight[0] <= sk.age_range_tight[1] <= sk.age_range_90[1]

    # Small +/-0.45y jitter around latched center must NOT flicker
    anchor_age = 28.0
    s_anchor, _, _ = skew_locker.update(3, _make_gaussian_estimate(age=anchor_age, prob_std=8.0, aleatoric_std=6.0))
    assert s_anchor.age_range_tight is not None and (s_anchor.age_range_tight[1] - s_anchor.age_range_tight[0]) == 5
    jitter_seen = {s_anchor.age_range_tight}
    for delta in (0.4, -0.4, 0.35, -0.35, 0.45, -0.45):
        sj, _, _ = skew_locker.update(3, _make_gaussian_estimate(age=anchor_age + delta, prob_std=8.0, aleatoric_std=6.0))
        assert sj.age_range_tight is not None
        jitter_seen.add(sj.age_range_tight)
    assert len(jitter_seen) == 1

    # 3. Uniform high-entropy OOD stream: Tight <=5y stays <= 5y while Conformal-90 stays wide & untouched
    uniform_est = _make_estimate(age=45.0, std=10.0, gender_logit=3.0)
    uniform_est.age_probs_101 = np.full(101, 1.0 / 101.0, dtype=np.float32)
    for _ in range(5):
        s_ood, _, _ = locker.update(4, uniform_est)
        assert s_ood.age_range_tight is not None
        assert (s_ood.age_range_tight[1] - s_ood.age_range_tight[0]) == 5
        assert (s_ood.age_range_90[1] - s_ood.age_range_90[0]) > 20
        assert s_ood.age_bracket_23 == "41-45"

    # 3b. Conformal-90 band boundary oscillations (17.95 <-> 18.05 and 39.95 <-> 40.05 where q_90 jumps)
    #     must stay flicker-free and strictly <= 5y inside Conformal-90
    for track_idx, boundary_age in ((5, 18.0), (6, 40.0)):
        band_locker = TargetLocker(age_ema_alpha=1.0, std_ema_alpha=1.0, range_hysteresis_years=0.85)
        seen_tights = []
        for step in range(12):
            a_osc = boundary_age + (0.05 if step % 2 == 0 else -0.05)
            s_osc, _, _ = band_locker.update(
                track_idx,
                _make_gaussian_estimate(age=a_osc, prob_std=5.0, aleatoric_std=1.5),
            )
            assert s_osc.age_range_tight is not None
            assert (s_osc.age_range_tight[1] - s_osc.age_range_tight[0]) <= 5
            assert s_osc.age_range_90[0] <= s_osc.age_range_tight[0] <= s_osc.age_range_tight[1] <= s_osc.age_range_90[1]
            seen_tights.append(s_osc.age_range_tight)
        assert len(set(seen_tights[2:])) == 1

    # 4. Constructor validation for tight_max_width
    for bad_kwargs in (
        {"tight_max_width": -1},
        {"tight_max_width": True},
        {"tight_max_width": np.bool_(True)},
        {"tight_max_width": float("nan")},
        {"tight_max_width": float("inf")},
        {"tight_max_width": 3.5},
        {"tight_min_width": 6},  # exceeds default tight_max_width=5
        {"tight_min_width": 4, "tight_max_width": 3},
    ):
        with pytest.raises(ValueError):
            TargetLocker(**bad_kwargs)  # type: ignore[arg-type]

    uncapped_locker = TargetLocker(tight_max_width=None)
    assert uncapped_locker.tight_max_width is None


def test_cli_write_image_bgr_is_atomic_and_cleans_temp_on_failure(tmp_path: Path, monkeypatch) -> None:
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    dest = tmp_path / "atomic_out.png"

    # 1. Successful atomic write leaves zero sibling .tmp.* artifacts
    biometrics_cli._write_image_bgr(dest, img)
    assert dest.is_file() and dest.stat().st_size > 0
    assert [p.name for p in tmp_path.iterdir()] == ["atomic_out.png"]

    # 1b. Valid long filename (bounded sibling temp prefix avoids ENAMETOOLONG / MAX_PATH)
    long_dest = tmp_path / ("a" * 160 + ".png")
    biometrics_cli._write_image_bgr(long_dest, img)
    assert long_dest.is_file() and long_dest.stat().st_size > 0
    long_dest.unlink()

    # 1c. Unsupported image extension raises OSError cleanly without creating destination or temp files
    bad_ext = tmp_path / "unsupported.xyz"
    with pytest.raises(OSError, match="Failed to encode"):
        biometrics_cli._write_image_bgr(bad_ext, img)
    assert not bad_ext.exists()
    assert [p.name for p in tmp_path.iterdir()] == ["atomic_out.png"]

    # 2. Failed os.replace cleans up temp file AND preserves previous destination bytes intact
    original_bytes = dest.read_bytes()

    def _boom_replace(_src, _dst):
        raise OSError("simulated-replace-failure")

    monkeypatch.setattr(biometrics_cli.os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated-replace-failure"):
        biometrics_cli._write_image_bgr(dest, np.zeros((64, 64, 3), dtype=np.uint8))

    assert dest.read_bytes() == original_bytes
    assert [p.name for p in tmp_path.iterdir()] == ["atomic_out.png"]
