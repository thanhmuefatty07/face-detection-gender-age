"""
Target Locker: Epistemic-Kalman Age Smoothing & Bounded Leaky Gender Accumulator
================================================================================
Eliminates age jitter and gender label flipping across consecutive video frames:
1. Epistemic-Kalman Filter for Continuous Age:
   Dynamically weights measurements using measurement variance R = sigma_aleatoric^2,
   monotonic posterior variance contraction, dynamic slew-rate limiting, and Huber
   innovation gating.
2. Bounded Leaky Bayesian Accumulator for Gender:
   Accumulates log-odds with leak factor gamma = 0.95 and saturation bounds [-6.0, 6.0].
3. TargetLocker:
   Supports both 1-shot lock mode and progressive multi-frame stabilization mode with:
   - 23-bracket Dirichlet evidence accumulation (`interval_alpha`) + Gaussian fallback.
   - Dual-condition boundary hysteresis (`resolve_age_interval_with_hysteresis`) +
     2-frame consecutive confirmation (`pending_interval_candidate`).
   - Confidence-gated progressive lock finalization and post-lock zero-jump freeze.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.biometrics.estimation.intervals import (
    FINE_AGE_INTERVALS,
    FINE_AGE_INTERVAL_MIDPOINTS,
    NUM_FINE_INTERVALS,
    get_fine_interval_for_age,
)


def resolve_age_interval_with_hysteresis(
    age: float,
    prev_idx: Optional[int] = None,
    margin: float = 0.85,
) -> Tuple[str, int, int, int]:
    """
    Resolve 23-bracket fine age interval with a continuous hysteresis deadband
    around the previous bracket's boundaries to prevent boundary oscillation.
    """
    cand_name, cand_idx, cand_low, cand_high = get_fine_interval_for_age(float(age))
    if prev_idx is None:
        return cand_name, cand_idx, cand_low, cand_high
    prev_i = int(prev_idx)
    if not (0 <= prev_i < len(FINE_AGE_INTERVALS)) or cand_idx == prev_i:
        return cand_name, cand_idx, cand_low, cand_high

    prev_name, prev_low, prev_high = FINE_AGE_INTERVALS[prev_i]
    low_bound = (float(prev_low) - 0.5) - float(margin)
    high_bound = (float(prev_high) + 0.5) + float(margin)
    if low_bound <= float(age) <= high_bound:
        return prev_name, prev_i, prev_low, prev_high
    return cand_name, cand_idx, cand_low, cand_high


class EpistemicAgeKalmanFilter:
    """
    Epistemic-Kalman filter for continuous age estimation.
    Measurement variance R is modulated by model's predicted aleatoric variance sigma^2,
    with monotonic posterior variance contraction, dynamic slew-rate limiting, and
    Huber-Kalman innovation gating to suppress extreme environmental outlier spikes.
    """

    def __init__(
        self,
        initial_age: float = 25.0,
        initial_std: float = 1.0,
        process_noise_q: float = 0.01,
        huber_delta: float = 2.5,
        process_noise: Optional[float] = None,
    ):
        safe_age = float(initial_age) if math.isfinite(float(initial_age)) else 25.0
        safe_std = (
            float(initial_std)
            if (math.isfinite(float(initial_std)) and float(initial_std) > 0.0)
            else 1.0
        )
        self.age = float(np.clip(safe_age, 0.0, 100.0))
        self.var = float(max(1e-4, safe_std ** 2))
        q_val = process_noise if process_noise is not None else process_noise_q
        self.q = float(max(0.0, q_val))
        self.huber_delta = float(huber_delta)
        self.updates: int = 0

    @staticmethod
    def compute_max_slew_delta(step_t: int, effective_std: float) -> float:
        """
        Dynamic slew-rate clamp on per-frame age updates:
        Delta_max(t, sigma_eff) = max(0.35, (4.5 / sqrt(t)) / (1 + 0.15 * max(0, sigma_eff - 3.0)))
        """
        t_safe = max(int(step_t), 1)
        sigma_excess = max(0.0, float(effective_std) - 3.0)
        delta = (4.5 / math.sqrt(float(t_safe))) * (1.0 / (1.0 + 0.15 * sigma_excess))
        return float(max(0.35, delta))

    def predict(self) -> float:
        """Coasting step when no measurement is received."""
        return self.age

    def update(self, measured_age: float, aleatoric_std: float) -> float:
        """
        Kalman predict and update step with heteroscedastic measurement noise,
        dynamic slew-rate clamping, monotonic variance contraction, and Huber gating.

        Args:
            measured_age: instantaneous age prediction from network
            aleatoric_std: predicted standard deviation sigma
        Returns:
            Smoothed age estimate
        """
        if not math.isfinite(float(measured_age)) or not math.isfinite(float(aleatoric_std)):
            return self.predict()

        self.updates += 1
        prev_var = float(self.var)

        safe_std = float(np.clip(float(aleatoric_std), 1e-2, 25.0))
        r = float(max(1e-4, safe_std ** 2))

        z_raw = float(np.clip(float(measured_age), 0.0, 100.0))
        max_delta = self.compute_max_slew_delta(self.updates, safe_std)
        raw_delta = z_raw - self.age
        clamped_delta = float(np.clip(raw_delta, -max_delta, max_delta))
        z = float(np.clip(self.age + clamped_delta, 0.0, 100.0))

        # Decaying process noise prevents variance inflation as observations accumulate
        effective_q = self.q / (1.0 + 0.5 * float(self.updates))
        p_pred = prev_var + effective_q

        innovation = z - self.age

        # Huber-Kalman robust innovation gating against multi-frame spikes
        innov_std = max(math.sqrt(max(p_pred + r, 1e-8)), 0.35)
        threshold = self.huber_delta * innov_std
        if self.huber_delta > 0.0 and abs(innovation) > threshold:
            scale = abs(innovation) / max(threshold, 1e-6)
            r = r * (scale ** 2)

        # Kalman gain
        k = p_pred / max(p_pred + r, 1e-8)

        # Update step with monotonic posterior variance contraction
        self.age = float(np.clip(self.age + k * innovation, 0.0, 100.0))
        raw_post_var = max((1.0 - k) * p_pred, 1e-4)
        self.var = float(min(prev_var, raw_post_var))

        return self.age


class BoundedLeakyGenderAccumulator:
    """
    Bounded Leaky Bayesian Accumulator for gender classification decisions.

    Update equation:
    L_t = clip(gamma * L_{t-1} + g_t, min_bound, max_bound)
    where g_t is the predicted gender logit (positive = Female, negative = Male).
    """

    def __init__(
        self,
        decay: float = 0.95,
        min_bound: float = -6.0,
        max_bound: float = 6.0,
        initial_logit: float = 0.0,
    ):
        self.decay = float(decay)
        self.min_bound = float(min_bound)
        self.max_bound = float(max_bound)
        safe_logit = float(initial_logit) if math.isfinite(float(initial_logit)) else 0.0
        self.log_odds = float(np.clip(safe_logit, self.min_bound, self.max_bound))

    def predict(self) -> float:
        """Leaky decay step when no new evidence is observed."""
        self.log_odds = self.decay * self.log_odds
        self.log_odds = float(np.clip(self.log_odds, self.min_bound, self.max_bound))
        return self.log_odds

    def update(self, gender_logit: float) -> float:
        """
        Updates log-odds with new evidence.

        Args:
            gender_logit: unnormalized logit (positive = Female)
        Returns:
            Updated log-odds
        """
        if not math.isfinite(float(gender_logit)):
            return self.predict()
        self.log_odds = self.decay * self.log_odds + float(gender_logit)
        self.log_odds = float(np.clip(self.log_odds, self.min_bound, self.max_bound))
        return self.log_odds

    @property
    def probability(self) -> float:
        """Posterior probability P(Female) from sigmoid of log-odds."""
        return float(1.0 / (1.0 + math.exp(-self.log_odds)))

    @property
    def label(self) -> str:
        """Discrete binary decision."""
        return "Female" if self.log_odds > 0.0 else "Male"


class TargetLocker:
    """
    Manages continuous biometric state locking for active video tracks.
    Supports both 1-shot lock mode (`lock_on_first_shot=True`) and progressive
    multi-frame stabilization mode (`lock_on_first_shot=False` or `min_lock_frames > 1`).
    """

    def __init__(
        self,
        gender_decay: float = 0.95,
        gender_bounds: float = 6.0,
        age_process_noise: float = 0.005,
        interval_hysteresis_margin: float = 0.85,
        lock_on_first_shot: Optional[bool] = None,
        min_lock_frames: int = 1,
        gender_lock_threshold: float = 1.6,
        gender_unlock_threshold: float = 0.8,
        lock_variance_threshold: float = 2.25,
    ):
        self.gender_decay = float(gender_decay)
        self.gender_bounds = float(gender_bounds)
        self.gender_lock_threshold = float(gender_lock_threshold)
        self.gender_unlock_threshold = float(gender_unlock_threshold)
        self.lock_variance_threshold = float(max(1e-3, lock_variance_threshold))
        self._explicit_lock_on_first_shot = lock_on_first_shot

        if lock_on_first_shot is False and int(min_lock_frames) <= 1:
            self.min_lock_frames = 5
        else:
            self.min_lock_frames = int(max(1, min_lock_frames))

        self.interval_hysteresis_margin = float(max(0.0, interval_hysteresis_margin))

        if lock_on_first_shot is None:
            self.lock_on_first_shot = (
                self.min_lock_frames == 1
                and abs(self.interval_hysteresis_margin - 0.85) < 1e-6
            )
        else:
            self.lock_on_first_shot = bool(lock_on_first_shot)

        # True progressive multi-frame mode when min_lock_frames > 1 or lock_on_first_shot is False
        self.progressive_mode: bool = (not self.lock_on_first_shot) and (
            self.min_lock_frames > 1 or self._explicit_lock_on_first_shot is False
        )

        self.age_process_noise = (
            0.05
            if (not self.lock_on_first_shot and age_process_noise == 0.005)
            else float(age_process_noise)
        )

        self.age_filters: Dict[int, EpistemicAgeKalmanFilter] = {}
        self.gender_accumulators: Dict[int, BoundedLeakyGenderAccumulator] = {}
        self.locked_intervals: Dict[int, int] = {}
        self.locked_genders: Dict[int, str] = {}
        self._initial_stds: Dict[int, float] = {}
        self._refinement_attempts: Dict[int, int] = {}
        self.frame_counts: Dict[int, int] = {}
        self.locked_first_shot_state: Dict[int, Dict[str, Any]] = {}
        self.first_shot_turbulent: Dict[int, bool] = {}
        self._measured_tracks: Set[int] = set()

        # 23-bracket Dirichlet concentration evidence (aliased as interval_posteriors)
        self.interval_alpha: Dict[int, np.ndarray] = {}
        self.interval_posteriors: Dict[int, np.ndarray] = self.interval_alpha

        # 2-frame consecutive candidate confirmation state for progressive mode
        self.pending_interval_candidate: Dict[int, Tuple[int, int]] = {}
        self._candidate_counts: Dict[int, Tuple[int, int]] = self.pending_interval_candidate

    @property
    def active_track_ids(self) -> Set[int]:
        """Returns the set of currently locked track IDs."""
        return set(self.age_filters.keys())

    def _resolve_first_shot_mode(self) -> bool:
        return bool(self.lock_on_first_shot)

    def resolve_age_interval_with_hysteresis(
        self,
        age: float,
        prev_idx: Optional[int] = None,
        margin: Optional[float] = None,
    ) -> Tuple[str, int, int, int]:
        eff_margin = self.interval_hysteresis_margin if margin is None else float(margin)
        return resolve_age_interval_with_hysteresis(age, prev_idx, margin=eff_margin)

    @staticmethod
    def _synthesize_gaussian_interval_probs(age_val: float, age_std: float) -> np.ndarray:
        sigma = max(float(age_std), 2.0)
        diffs = FINE_AGE_INTERVAL_MIDPOINTS - float(np.clip(age_val, 0.0, 100.0))
        probs = np.exp(-0.5 * (diffs / sigma) ** 2).astype(np.float64)
        total = float(np.sum(probs))
        if total <= 1e-12:
            probs = np.ones(NUM_FINE_INTERVALS, dtype=np.float64) / float(NUM_FINE_INTERVALS)
        else:
            probs /= total
        return probs

    def _accumulate_dirichlet_interval_evidence(
        self,
        track_id: int,
        age_pred: float,
        age_std: float,
        quality_weight: float = 1.0,
        age_interval_probs: Optional[np.ndarray] = None,
        initialize: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        has_explicit_probs = False
        if age_interval_probs is not None:
            arr = np.asarray(age_interval_probs, dtype=np.float64).reshape(-1)
            if arr.size == NUM_FINE_INTERVALS and np.all(np.isfinite(arr)):
                arr = np.clip(arr, 1e-6, None)
                arr_sum = float(np.sum(arr))
                if arr_sum > 1e-12:
                    probs = arr / arr_sum
                    has_explicit_probs = True
                else:
                    probs = self._synthesize_gaussian_interval_probs(age_pred, age_std)
            else:
                probs = self._synthesize_gaussian_interval_probs(age_pred, age_std)
        else:
            probs = self._synthesize_gaussian_interval_probs(age_pred, age_std)

        gain = max(float(quality_weight), 0.05) * 2.5
        if initialize or track_id not in self.interval_alpha:
            self.interval_alpha[track_id] = 1.0 + gain * probs
        else:
            prev_alpha = self.interval_alpha[track_id]
            prior_excess = np.maximum(prev_alpha - 1.0, 0.0)
            self.interval_alpha[track_id] = 1.0 + 0.92 * prior_excess + gain * probs
        return self.interval_alpha[track_id], has_explicit_probs

    def is_lock_finalized(self, track_id: int) -> bool:
        """
        Returns True if `track_id` has an established, sealed lock that requires
        no further state changes.
        """
        if track_id not in self._measured_tracks:
            return False
        if self.progressive_mode:
            return track_id in self.locked_first_shot_state
        if not self._resolve_first_shot_mode():
            return False
        init_std = self._initial_stds.get(track_id, 1.0)
        if init_std <= 3.50:
            return True
        return self._refinement_attempts.get(track_id, 0) >= 5

    def update(
        self,
        track_id: int,
        age_pred: float = 25.0,
        aleatoric_std: float = 1.0,
        gender_logit: float = 0.0,
        has_measurement: bool = True,
        epistemic_std: float = 0.0,
        yaw: float = 0.0,
        pitch: float = 0.0,
        age_interval_probs: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Updates continuous biometric target lock for a specified track.
        Supports both 1-shot immediate lock mode and progressive multi-frame
        confidence-gated lock mode with post-lock zero-jump freeze.
        """
        valid_measurement = bool(
            has_measurement
            and math.isfinite(float(age_pred))
            and math.isfinite(float(aleatoric_std))
            and math.isfinite(float(gender_logit))
        )

        # In progressive mode, once lock is finalized, return the frozen snapshot on both measured
        # and skipped/coasted frames so post-lock frame jumping is 0.00 years / 0% bracket flips
        # and gender confidence never decays toward 0.50 during isolated skipped inference frames.
        if (
            self.progressive_mode
            and track_id in self.locked_first_shot_state
        ):
            if valid_measurement:
                self.frame_counts[track_id] = self.frame_counts.get(track_id, 1) + 1
            frozen = dict(self.locked_first_shot_state[track_id])
            frozen["frames_observed"] = self.frame_counts.get(track_id, frozen.get("frames_observed", 1))
            frozen["is_locked"] = True
            frozen["is_lock_finalized"] = True
            self.locked_first_shot_state[track_id] = frozen
            return frozen

        pose_dist = math.sqrt(float(yaw) ** 2 + float(pitch) ** 2)
        pose_penalty = 1.0 + max(0.0, (pose_dist - 15.0) / 12.0) ** 2
        if valid_measurement:
            comb_std = math.sqrt(float(aleatoric_std) ** 2 + float(epistemic_std) ** 2)
            safe_std = max(1e-4, comb_std * pose_penalty)
        else:
            safe_std = 1.0
        g_weight = min(1.0, (2.0 / safe_std) ** 2) if valid_measurement else 1.0

        is_new_track = track_id not in self.age_filters
        is_first_measurement = valid_measurement and (track_id not in self._measured_tracks)

        if is_new_track or is_first_measurement:
            if self._should_use_first_shot_anchor(valid_measurement):
                anchor_std = max(0.15, min(0.50, 0.20 * safe_std)) if valid_measurement else 1.0
            else:
                anchor_std = safe_std if valid_measurement else 1.0

            self.age_filters[track_id] = EpistemicAgeKalmanFilter(
                initial_age=age_pred if valid_measurement else 25.0,
                initial_std=anchor_std,
                process_noise_q=self.age_process_noise,
            )
            init_logit = (float(gender_logit) * g_weight) if valid_measurement else 0.0
            self.gender_accumulators[track_id] = BoundedLeakyGenderAccumulator(
                decay=self.gender_decay,
                min_bound=-self.gender_bounds,
                max_bound=self.gender_bounds,
                initial_logit=init_logit,
            )
            locked_age = self.age_filters[track_id].age
            log_odds = self.gender_accumulators[track_id].log_odds
            iv_name, iv_idx, iv_low, iv_high = get_fine_interval_for_age(locked_age)
            gender_label = self.gender_accumulators[track_id].label
            self.frame_counts[track_id] = 1 if valid_measurement else 0

            if valid_measurement:
                alpha_vec, has_explicit_probs = self._accumulate_dirichlet_interval_evidence(
                    track_id=track_id,
                    age_pred=locked_age,
                    age_std=safe_std,
                    quality_weight=g_weight,
                    age_interval_probs=age_interval_probs,
                    initialize=True,
                )
                if has_explicit_probs:
                    post_p = alpha_vec / max(float(np.sum(alpha_vec)), 1e-12)
                    gauss_p = self._synthesize_gaussian_interval_probs(locked_age, max(safe_std, 2.0))
                    fused_p = 0.65 * post_p + 0.35 * gauss_p
                    top_idx = int(np.argmax(fused_p))
                    if abs(top_idx - iv_idx) <= 1 and fused_p[top_idx] >= 1.15 * max(fused_p[iv_idx], 1e-8):
                        iv_name, iv_low, iv_high = FINE_AGE_INTERVALS[top_idx]
                        iv_idx = top_idx

                self._measured_tracks.add(track_id)
                self.locked_intervals[track_id] = iv_idx
                self.locked_genders[track_id] = gender_label
                self._initial_stds[track_id] = safe_std
                self._refinement_attempts[track_id] = 0
                self.pending_interval_candidate[track_id] = (iv_idx, 0)
            elif track_id not in self.locked_intervals:
                self.locked_intervals[track_id] = iv_idx
                self.locked_genders[track_id] = gender_label
                self.pending_interval_candidate[track_id] = (iv_idx, 0)
        else:
            if valid_measurement:
                self.frame_counts[track_id] = self.frame_counts.get(track_id, 1) + 1
                meas_std = max(safe_std * 2.5, 2.0) if self._resolve_first_shot_mode() else safe_std
                locked_age = self.age_filters[track_id].update(age_pred, meas_std)
                log_odds = self.gender_accumulators[track_id].update(float(gender_logit) * g_weight)
                alpha_vec, has_explicit_probs = self._accumulate_dirichlet_interval_evidence(
                    track_id=track_id,
                    age_pred=locked_age,
                    age_std=safe_std,
                    quality_weight=g_weight,
                    age_interval_probs=age_interval_probs,
                    initialize=False,
                )
            else:
                locked_age = self.age_filters[track_id].predict()
                log_odds = self.gender_accumulators[track_id].predict()
                alpha_vec = self.interval_alpha.get(track_id)
                has_explicit_probs = False

            iv_name, iv_idx, iv_low, iv_high = get_fine_interval_for_age(locked_age)
            gender_label = self.gender_accumulators[track_id].label

            if track_id in self.locked_intervals:
                prev_idx = self.locked_intervals[track_id]
                prev_name, prev_low, prev_high = FINE_AGE_INTERVALS[prev_idx]
                init_std = self._initial_stds.get(track_id, 1.0)

                if self._resolve_first_shot_mode():
                    prev_attempts = self._refinement_attempts.get(track_id, 0)
                    if valid_measurement and init_std > 3.50:
                        self._refinement_attempts[track_id] = prev_attempts + 1
                    if (
                        init_std > 3.50
                        and prev_attempts < 5
                        and valid_measurement
                        and (safe_std <= 3.50 or safe_std <= 0.60 * init_std)
                    ):
                        # Upgrade an initially occluded/blurry/turbulent first-shot lock once a sharper view arrives
                        self.age_filters[track_id].age = float(np.clip(float(age_pred), 0.0, 100.0))
                        locked_age = self.age_filters[track_id].age
                        iv_name, iv_idx, iv_low, iv_high = get_fine_interval_for_age(locked_age)
                        if abs(float(gender_logit)) > 0.35:
                            gender_label = "Female" if float(gender_logit) > 0.0 else "Male"
                            self.gender_accumulators[track_id].log_odds = math.copysign(
                                max(3.0, abs(float(gender_logit))), float(gender_logit)
                            )
                            log_odds = self.gender_accumulators[track_id].log_odds
                        self.locked_intervals[track_id] = iv_idx
                        self.locked_genders[track_id] = gender_label
                        self._initial_stds[track_id] = min(safe_std, 3.0)
                    else:
                        if self._refinement_attempts.get(track_id, 0) >= 5:
                            self._initial_stds[track_id] = min(init_std, 3.0)
                        iv_name, iv_idx, iv_low, iv_high = prev_name, prev_idx, prev_low, prev_high
                        gender_label = self.locked_genders.get(track_id, gender_label)
                        locked_age = float(np.clip(locked_age, float(iv_low), float(iv_high)))
                        self.age_filters[track_id].age = locked_age
                else:
                    # Continuous hysteresis deadband check
                    hyst_name, hyst_idx, hyst_low, hyst_high = self.resolve_age_interval_with_hysteresis(
                        locked_age, prev_idx, margin=self.interval_hysteresis_margin
                    )
                    cand_name, cand_idx, cand_low, cand_high = hyst_name, hyst_idx, hyst_low, hyst_high

                    # Fuse Dirichlet posterior evidence when 23-bracket probabilities were supplied
                    if has_explicit_probs and alpha_vec is not None:
                        post_p = alpha_vec / max(float(np.sum(alpha_vec)), 1e-12)
                        gauss_p = self._synthesize_gaussian_interval_probs(
                            locked_age, max(math.sqrt(self.age_filters[track_id].var), 1.75)
                        )
                        fused_p = 0.65 * post_p + 0.35 * gauss_p
                        dir_idx = int(np.argmax(fused_p))
                        if dir_idx != prev_idx and cand_idx == prev_idx:
                            in_inner_core = (float(prev_low) + 0.25) <= locked_age <= (float(prev_high) - 0.25)
                            if not in_inner_core and abs(dir_idx - prev_idx) == 1:
                                if fused_p[dir_idx] >= 1.40 * max(fused_p[prev_idx], 1e-8):
                                    cand_name, cand_low, cand_high = FINE_AGE_INTERVALS[dir_idx]
                                    cand_idx = dir_idx

                    # In progressive mode, require BOTH continuous hysteresis AND 2 consecutive frames
                    # of agreement before switching to an adjacent age bracket (|cand_idx - prev_idx| == 1)
                    if self.progressive_mode and cand_idx != prev_idx:
                        if abs(cand_idx - prev_idx) == 1:
                            pend_idx, pend_cnt = self.pending_interval_candidate.get(track_id, (prev_idx, 0))
                            if cand_idx == pend_idx:
                                pend_cnt += 1
                            else:
                                pend_idx = cand_idx
                                pend_cnt = 1
                            self.pending_interval_candidate[track_id] = (pend_idx, pend_cnt)
                            if pend_cnt < 2:
                                cand_name, cand_idx, cand_low, cand_high = prev_name, prev_idx, prev_low, prev_high
                            else:
                                self.pending_interval_candidate[track_id] = (cand_idx, 0)
                        else:
                            self.pending_interval_candidate[track_id] = (cand_idx, 0)
                    else:
                        self.pending_interval_candidate[track_id] = (cand_idx, 0)

                    iv_name, iv_idx, iv_low, iv_high = cand_name, cand_idx, cand_low, cand_high
                    self.locked_intervals[track_id] = iv_idx
                    self._initial_stds[track_id] = min(init_std, safe_std)

        gender_prob = self.gender_accumulators[track_id].probability
        gender_conf = gender_prob if gender_label == "Female" else (1.0 - gender_prob)
        age_ci95 = float(min(1.96 * math.sqrt(max(self.age_filters[track_id].var, 1e-6)), 15.0))
        frames_obs = self.frame_counts.get(track_id, 1)

        self.locked_intervals[track_id] = iv_idx
        self.locked_genders[track_id] = gender_label

        is_finalized = False
        is_locked = False
        if self._resolve_first_shot_mode():
            is_finalized = self.is_lock_finalized(track_id)
            is_locked = bool(track_id in self._measured_tracks)
            self.first_shot_turbulent[track_id] = not is_finalized
        elif self.progressive_mode:
            kf_var = self.age_filters[track_id].var
            gender_ready = (abs(log_odds) >= self.gender_lock_threshold) or (
                frames_obs >= 2 * self.min_lock_frames
            )
            var_ready = kf_var <= self.lock_variance_threshold
            if valid_measurement and frames_obs >= self.min_lock_frames and var_ready and gender_ready:
                is_finalized = True
                is_locked = True
                self.first_shot_turbulent[track_id] = False
        else:
            is_locked = abs(log_odds) >= self.gender_lock_threshold

        state_dict: Dict[str, Any] = {
            "locked_age": locked_age,
            "locked_age_interval": iv_name,
            "locked_age_interval_idx": iv_idx,
            "locked_age_bounds": (iv_low, iv_high),
            "age_ci95": round(age_ci95, 2),
            "locked_gender": gender_label,
            "gender_prob": gender_prob,
            "gender_conf": round(gender_conf, 4),
            "log_odds": log_odds,
            "is_locked": is_locked,
            "is_lock_finalized": is_finalized,
            "frames_observed": frames_obs,
        }

        if is_finalized or (self._resolve_first_shot_mode() and valid_measurement):
            self.locked_first_shot_state[track_id] = dict(state_dict)

        return state_dict

    def _should_use_first_shot_anchor(self, valid_measurement: bool) -> bool:
        return bool(self._resolve_first_shot_mode() and valid_measurement)

    def _resolve_first_shot_shot_anchor(self, valid_measurement: bool) -> bool:
        return self._should_use_first_shot_anchor(valid_measurement)

    def coast(self, track_id: int) -> Optional[Dict[str, Any]]:
        """Advances track without measurement (during temporary occlusion)."""
        if track_id not in self.age_filters:
            return None
        return self.update(track_id=track_id, has_measurement=False)

    def reset(self) -> None:
        """Clears all locked target states so the next frame re-acquires fresh locks."""
        self.age_filters.clear()
        self.gender_accumulators.clear()
        self.locked_intervals.clear()
        self.locked_genders.clear()
        self._initial_stds.clear()
        self._refinement_attempts.clear()
        self.frame_counts.clear()
        self.locked_first_shot_state.clear()
        self.first_shot_turbulent.clear()
        self.interval_alpha.clear()
        self.pending_interval_candidate.clear()
        self._measured_tracks.clear()

    def prune_inactive(self, active_track_ids: List[int] | Set[int]) -> None:
        """Removes state trackers for tracks that are no longer active."""
        active_set = set(active_track_ids)
        to_remove = [tid for tid in self.age_filters if tid not in active_set]
        for tid in to_remove:
            self.age_filters.pop(tid, None)
            self.gender_accumulators.pop(tid, None)
            self.locked_intervals.pop(tid, None)
            self.locked_genders.pop(tid, None)
            self._initial_stds.pop(tid, None)
            self._refinement_attempts.pop(tid, None)
            self.frame_counts.pop(tid, None)
            self.locked_first_shot_state.pop(tid, None)
            self.first_shot_turbulent.pop(tid, None)
            self.interval_alpha.pop(tid, None)
            self.pending_interval_candidate.pop(tid, None)
            self._measured_tracks.discard(tid)

    def prune_stale_tracks(self, active_track_ids: Set[int] | List[int]) -> None:
        """Alias for prune_inactive."""
        self.prune_inactive(active_track_ids)
