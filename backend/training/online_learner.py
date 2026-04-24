"""
backend/training/online_learner.py

Online learning loop — the agent continues improving from real
pipeline outcomes as they arrive, without stopping for offline
batch training.

Architecture:
  ┌─────────────────────────────────────────────────────┐
  │              Online Learning Loop                    │
  │                                                     │
  │  GitHub/GitLab webhook                              │
  │      │                                              │
  │      ▼                                              │
  │  extract_features() → state (11-dim)                │
  │      │                                              │
  │      ▼                                              │
  │  agent.select_action() → decision (skip/part/full)  │
  │      │                                              │
  │      ▼                                              │
  │  CI/CD pipeline runs...                             │
  │      │                                              │
  │      ▼                                              │
  │  POST /webhook/pipeline_result → (success/fail)     │
  │      │                                              │
  │      ▼                                              │
  │  compute_reward() → R                               │
  │      │                                              │
  │      ▼                                              │
  │  agent.store(s, a, r, s', done)                     │
  │  agent.update()  ← gradient step                    │
  └─────────────────────────────────────────────────────┘

Usage:
    from training.online_learner import OnlineLearner
    learner = OnlineLearner(agent)
    # On decision:
    txn_id = learner.begin_transaction(state, action)
    # When pipeline completes:
    learner.complete_transaction(txn_id, success=True, duration_sec=185)
"""
import time
import uuid
import logging
from collections import OrderedDict
from threading import Lock
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger("rl-cicd.online")


# ─── Transaction store ────────────────────────────────────────────────────────

class PipelineTransaction:
    """
    Represents an in-flight pipeline decision awaiting its outcome.
    Expires after ttl_seconds to prevent unbounded memory growth.
    """

    TTL = 3600 * 2  # 2 hours max pipeline time

    def __init__(
        self,
        txn_id: str,
        state: np.ndarray,
        action: int,
        commit_id: str,
        author_email: str = "",
    ):
        self.txn_id = txn_id
        self.state = state.copy()
        self.action = action
        self.commit_id = commit_id
        self.author_email = author_email
        self.created_at = time.time()

    @property
    def expired(self) -> bool:
        return time.time() - self.created_at > self.TTL

    def age_seconds(self) -> float:
        return time.time() - self.created_at


# ─── Reward shaping for real outcomes ────────────────────────────────────────

def compute_real_reward(
    action: int,
    pipeline_success: bool,
    actual_duration_sec: float,
    defect_found_in_prod: bool = False,
    coverage_pct: Optional[float] = None,
) -> Tuple[float, dict]:
    """
    Compute the reward from a real pipeline outcome.

    Args:
        action:               The action taken (0=skip, 1=partial, 2=full)
        pipeline_success:     Did the pipeline pass?
        actual_duration_sec:  Actual wall-clock pipeline duration
        defect_found_in_prod: Was a defect found in production after deploy?
        coverage_pct:         Test coverage percentage (optional signal)

    Returns:
        (reward, info_dict)
    """
    FULL_T = 600.0
    W_SPEED = 1.0
    W_PENALTY = 5.0
    W_COVERAGE_BONUS = 0.1

    # Time savings vs always-running full tests
    t_saved = max(0.0, (FULL_T - actual_duration_sec) / FULL_T)
    t_saved = min(t_saved, 1.0)

    # Production defect: severe penalty
    defect_penalty = W_PENALTY if defect_found_in_prod else 0.0

    # Pipeline failure on skip/partial: moderate penalty (miscalibrated action)
    miscal_penalty = 0.0
    if not pipeline_success and action in (0, 1):
        # Agent chose to skip/partial but pipeline caught a bug — update signal
        miscal_penalty = 1.5

    # Coverage bonus: optional encouragement for running tests
    coverage_bonus = 0.0
    if coverage_pct is not None and action == 2:  # full testing
        coverage_bonus = W_COVERAGE_BONUS * (coverage_pct / 100.0)

    reward = t_saved * W_SPEED - defect_penalty - miscal_penalty + coverage_bonus

    info = {
        "t_saved_ratio": round(t_saved, 4),
        "actual_duration_sec": round(actual_duration_sec, 1),
        "defect_penalty": defect_penalty,
        "miscal_penalty": round(miscal_penalty, 3),
        "coverage_bonus": round(coverage_bonus, 4),
        "reward": round(reward, 4),
    }
    return float(reward), info


# ─── OnlineLearner ────────────────────────────────────────────────────────────

class OnlineLearner:
    """
    Maintains an in-flight transaction store and performs online agent
    updates as pipeline results arrive.
    """

    def __init__(self, agent, update_every: int = 1, max_pending: int = 500):
        """
        Args:
            agent:         DQNAgent or DuelingDQNAgent instance
            update_every:  Trigger a gradient step every N completed transactions
            max_pending:   Max in-flight transactions before oldest are evicted
        """
        self.agent = agent
        self.update_every = update_every
        self.max_pending = max_pending
        self._lock = Lock()
        self._pending: OrderedDict[str, PipelineTransaction] = OrderedDict()
        self._completed = 0
        self._total_reward = 0.0
        self._update_losses = []
        self._evicted = 0
        self._rewards_history = []

    def begin_transaction(
        self,
        state: np.ndarray,
        action: int,
        commit_id: str = "",
        author_email: str = "",
    ) -> str:
        """
        Register a pipeline decision. Returns a transaction ID that
        must be passed back when the pipeline completes.
        """
        txn_id = str(uuid.uuid4())[:12]
        txn = PipelineTransaction(txn_id, state, action, commit_id, author_email)

        with self._lock:
            # Evict oldest if over capacity
            while len(self._pending) >= self.max_pending:
                oldest_id, oldest = next(iter(self._pending.items()))
                del self._pending[oldest_id]
                self._evicted += 1
                logger.warning(
                    "Evicted pending transaction %s (age=%.0fs)",
                    oldest_id, oldest.age_seconds()
                )
            self._pending[txn_id] = txn

        logger.debug("Transaction started: %s action=%d commit=%s", txn_id, action, commit_id)
        return txn_id

    def complete_transaction(
        self,
        txn_id: str,
        pipeline_success: bool,
        actual_duration_sec: float = 300.0,
        defect_found_in_prod: bool = False,
        coverage_pct: Optional[float] = None,
        next_state: Optional[np.ndarray] = None,
    ) -> Optional[dict]:
        """
        Called when a pipeline run finishes.
        Computes the reward, stores the transition, and triggers a gradient
        update if enough transitions have accumulated.

        Returns the outcome info dict, or None if txn_id is unknown/expired.
        """
        with self._lock:
            txn = self._pending.pop(txn_id, None)

        if txn is None:
            logger.warning("Unknown or already-completed transaction: %s", txn_id)
            return None

        if txn.expired:
            logger.warning("Transaction %s expired (age=%.0fs)", txn_id, txn.age_seconds())

        # Compute reward from real outcome
        reward, info = compute_real_reward(
            action=txn.action,
            pipeline_success=pipeline_success,
            actual_duration_sec=actual_duration_sec,
            defect_found_in_prod=defect_found_in_prod,
            coverage_pct=coverage_pct,
        )

        # next_state: if not provided, sample a new state from env
        if next_state is None:
            # Use the env's sampler (import inline to avoid circular dep)
            from env.cicd_env import CICDPipelineEnv
            env = CICDPipelineEnv.__new__(CICDPipelineEnv)
            env._rng = np.random.default_rng()
            next_state = env._sample_state()

        # Store transition in replay buffer and trigger update
        self.agent.store(txn.state, txn.action, reward, next_state, done=False)
        loss = None
        with self._lock:
            self._completed += 1
            self._total_reward += reward
            self._rewards_history.append(reward)
            if len(self._rewards_history) > 1000:
                self._rewards_history.pop(0)

            if self._completed % self.update_every == 0:
                loss = self.agent.update()
                if loss is not None:
                    self._update_losses.append(float(loss))

        info.update({
            "txn_id": txn_id,
            "commit_id": txn.commit_id,
            "action": txn.action,
            "pipeline_success": pipeline_success,
            "loss": round(loss, 6) if loss is not None else None,
            "completed_total": self._completed,
            "epsilon": round(self.agent.epsilon, 6),
        })

        logger.info(
            "Transaction completed: %s action=%d reward=%.3f success=%s loss=%s",
            txn_id, txn.action, reward, pipeline_success,
            f"{loss:.4f}" if loss is not None else "n/a"
        )
        return info

    def evict_expired(self):
        """Remove all expired transactions. Call periodically."""
        with self._lock:
            expired_ids = [
                tid for tid, txn in self._pending.items() if txn.expired
            ]
            for tid in expired_ids:
                del self._pending[tid]
                self._evicted += 1
        if expired_ids:
            logger.info("Evicted %d expired transactions", len(expired_ids))

    def stats(self) -> dict:
        with self._lock:
            return {
                "pending_transactions": len(self._pending),
                "completed_total": self._completed,
                "evicted_total": self._evicted,
                "mean_reward": round(
                    np.mean(self._rewards_history) if self._rewards_history else 0.0, 4
                ),
                "recent_mean_reward": round(
                    np.mean(self._rewards_history[-50:]) if self._rewards_history else 0.0, 4
                ),
                "mean_loss": round(
                    np.mean(self._update_losses[-50:]) if self._update_losses else 0.0, 6
                ),
                "agent_epsilon": round(self.agent.epsilon, 6),
                "agent_train_step": self.agent.train_step,
                "replay_buffer_size": len(self.agent.replay_buffer),
            }
