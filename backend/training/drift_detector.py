"""
backend/training/drift_detector.py

Data drift detection for the RL CI/CD pipeline.
Monitors whether the incoming commit state distribution has shifted
significantly from the distribution seen during training — which would
indicate the agent needs retraining.

Detection methods:
  1. Population Stability Index (PSI) — industry standard for feature drift
  2. Running mean/std shift — lightweight continuous monitoring
  3. Kolmogorov-Smirnov test — for small windows

Usage:
    detector = DriftDetector(reference_states, window=200)
    detector.add_observation(new_state)
    report = detector.check()
    if report["drift_detected"]:
        print(f"Drift in features: {report['drifted_features']}")
"""
import logging
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger("rl-cicd.drift")

STATE_FEATURE_NAMES = [
    "lines_changed",
    "file_complexity",
    "file_type_risk",
    "dev_success_rate",
    "dev_commit_freq",
    "dev_risk_score",
    "queue_length",
    "pipeline_latency",
    "resource_utilization",
    "time_since_last_fail",
    "hour_of_day",
]


# ─── PSI ─────────────────────────────────────────────────────────────────────

def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """
    Population Stability Index between two 1-D distributions.

    PSI < 0.10 → No significant change
    PSI 0.10–0.25 → Moderate change — monitor closely
    PSI > 0.25 → Significant drift — retrain

    Both arrays are assumed to be in [0, 1].
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    eps = 1e-6

    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current, bins=bins)

    ref_pct = ref_counts / max(ref_counts.sum(), 1) + eps
    cur_pct = cur_counts / max(cur_counts.sum(), 1) + eps

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(psi, 6)


def ks_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """
    Kolmogorov-Smirnov test statistic D = max|F_a(x) - F_b(x)|.
    No scipy required — pure NumPy implementation.
    """
    combined = np.concatenate([a, b])
    combined.sort()
    cdf_a = np.searchsorted(np.sort(a), combined, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), combined, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))


# ─── DriftDetector ────────────────────────────────────────────────────────────

class DriftDetector:
    """
    Monitors incoming commit state distributions for drift.

    Args:
        reference_states:  (N, 11) array — training-time distribution baseline
        window:            Number of recent observations to compare against reference
        psi_threshold:     PSI above this triggers drift alert (default 0.25)
        ks_threshold:      KS statistic above this triggers alert (default 0.15)
        check_every:       Check drift every N new observations
    """

    def __init__(
        self,
        reference_states: np.ndarray,
        window: int = 200,
        psi_threshold: float = 0.25,
        ks_threshold: float = 0.15,
        check_every: int = 50,
    ):
        assert reference_states.shape[1] == 11, "Expected 11-dim state"
        self.reference = reference_states
        self.window = window
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold
        self.check_every = check_every
        self._buffer: deque = deque(maxlen=window)
        self._n_observed: int = 0
        self._last_report: Optional[dict] = None
        self._drift_events: List[dict] = []

        # Compute reference per-feature statistics
        self._ref_mean = reference_states.mean(axis=0)
        self._ref_std = reference_states.std(axis=0) + 1e-8

    def add_observation(self, state: np.ndarray) -> Optional[dict]:
        """
        Add a new state observation. Returns a drift report if drift is detected,
        otherwise None.
        """
        self._buffer.append(state.copy())
        self._n_observed += 1

        if (len(self._buffer) >= min(self.window, 50) and
                self._n_observed % self.check_every == 0):
            report = self.check()
            if report["drift_detected"]:
                self._drift_events.append(report)
                logger.warning(
                    "DATA DRIFT DETECTED — %d drifted features: %s",
                    len(report["drifted_features"]),
                    report["drifted_features"],
                )
            return report
        return None

    def check(self) -> dict:
        """
        Run drift checks on the current window vs reference.
        Returns a comprehensive drift report.
        """
        if len(self._buffer) < 10:
            return {"drift_detected": False, "reason": "insufficient_data"}

        current = np.array(self._buffer)
        n_features = self.reference.shape[1]

        psi_scores: Dict[str, float] = {}
        ks_scores: Dict[str, float] = {}
        mean_shifts: Dict[str, float] = {}
        drifted_features: List[str] = []

        for i in range(n_features):
            fname = STATE_FEATURE_NAMES[i]
            ref_col = self.reference[:, i]
            cur_col = current[:, i]

            psi = compute_psi(ref_col, cur_col)
            ks = ks_statistic(ref_col, cur_col)
            mean_shift = abs(cur_col.mean() - self._ref_mean[i]) / self._ref_std[i]

            psi_scores[fname] = psi
            ks_scores[fname] = round(ks, 4)
            mean_shifts[fname] = round(mean_shift, 4)

            if psi > self.psi_threshold or ks > self.ks_threshold:
                drifted_features.append(fname)

        overall_psi = np.mean(list(psi_scores.values()))
        drift_detected = len(drifted_features) > 0

        # Current window statistics
        cur_mean = current.mean(axis=0)
        cur_std = current.std(axis=0)

        report = {
            "drift_detected": drift_detected,
            "drifted_features": drifted_features,
            "n_drifted": len(drifted_features),
            "overall_psi": round(float(overall_psi), 4),
            "psi_threshold": self.psi_threshold,
            "ks_threshold": self.ks_threshold,
            "n_reference": len(self.reference),
            "n_window": len(self._buffer),
            "n_observed_total": self._n_observed,
            "per_feature": {
                fname: {
                    "psi": round(psi_scores[fname], 4),
                    "ks": ks_scores[fname],
                    "mean_shift_sigma": mean_shifts[fname],
                    "ref_mean": round(float(self._ref_mean[i]), 4),
                    "cur_mean": round(float(cur_mean[i]), 4),
                    "ref_std": round(float(self._ref_std[i]), 4),
                    "cur_std": round(float(cur_std[i]), 4),
                    "drifted": fname in drifted_features,
                }
                for i, fname in enumerate(STATE_FEATURE_NAMES)
            },
            "recommendation": (
                "RETRAIN AGENT — distribution shift exceeds thresholds."
                if drift_detected else
                "No action needed — distribution is stable."
            ),
        }
        self._last_report = report
        return report

    def drift_history(self) -> List[dict]:
        """Return all drift events detected so far."""
        return list(self._drift_events)

    def generate_reference_from_env(self, n_samples: int = 2000) -> np.ndarray:
        """Generate a fresh reference distribution from the environment."""
        from env.cicd_env import CICDPipelineEnv
        env = CICDPipelineEnv(max_steps=n_samples, seed=0)
        states = np.array([env._sample_state() for _ in range(n_samples)], dtype=np.float32)
        return states

    def reset_reference(self, new_reference: np.ndarray):
        """Update the reference distribution (call after retraining)."""
        assert new_reference.shape[1] == 11
        self.reference = new_reference
        self._ref_mean = new_reference.mean(axis=0)
        self._ref_std = new_reference.std(axis=0) + 1e-8
        self._buffer.clear()
        logger.info("Drift detector reference reset (%d samples)", len(new_reference))


def build_reference_from_training_data(training_results_path: str = "data/training_results.json") -> np.ndarray:
    """
    Build a reference distribution by replaying the environment
    with seeds from training. Used to initialize the drift detector
    with the exact distribution the agent was trained on.
    """
    from env.cicd_env import CICDPipelineEnv
    env = CICDPipelineEnv(max_steps=500, seed=42)
    states = []
    for seed in range(50):
        env.reset(seed=seed)
        for _ in range(40):
            state = env._sample_state()
            states.append(state)
    return np.array(states, dtype=np.float32)
