"""
backend/api/ab_testing.py

Live A/B testing framework — split incoming commit traffic between
two policies (e.g., current production DQN vs a challenger model)
and track which performs better in terms of reward, defect rate, and
time savings.

Usage:
    from api.ab_testing import ABTestManager, router as ab_router
    app.include_router(ab_router, prefix="/ab")

    # Start an experiment
    POST /ab/start  {"name": "dqn-v2-vs-v1", "split": 0.5}

    # Route traffic (called internally by /api/decide)
    manager.route(state) → (action, variant_name)

    # Check results
    GET /ab/results
"""
import time
import uuid
import numpy as np
from collections import defaultdict
from threading import Lock
from typing import Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field


router = APIRouter()


# ─── Data models ──────────────────────────────────────────────────────────────

class ABStartRequest(BaseModel):
    name: str = Field(..., description="Human-readable experiment name")
    split: float = Field(default=0.5, ge=0.0, le=1.0,
                         description="Fraction of traffic to challenger (B)")
    description: str = ""


class VariantStats:
    """Running statistics for one A/B variant."""

    def __init__(self, variant: str):
        self.variant = variant
        self.n: int = 0
        self.rewards: List[float] = []
        self.defects: int = 0
        self.time_saved: float = 0.0
        self.actions: Dict[int, int] = {0: 0, 1: 0, 2: 0}

    def record(self, action: int, reward: float, defect: bool, time_saved_sec: float):
        self.n += 1
        self.rewards.append(reward)
        if defect:
            self.defects += 1
        self.time_saved += time_saved_sec
        self.actions[action] = self.actions.get(action, 0) + 1

    @property
    def mean_reward(self) -> float:
        return float(np.mean(self.rewards)) if self.rewards else 0.0

    @property
    def defect_rate(self) -> float:
        return self.defects / max(self.n, 1)

    @property
    def sem_reward(self) -> float:
        """Standard error of the mean reward — for significance testing."""
        if len(self.rewards) < 2:
            return float("inf")
        return float(np.std(self.rewards, ddof=1) / np.sqrt(len(self.rewards)))

    def to_dict(self) -> dict:
        action_names = {0: "skip", 1: "partial", 2: "full"}
        total_a = max(sum(self.actions.values()), 1)
        return {
            "variant": self.variant,
            "n_decisions": self.n,
            "mean_reward": round(self.mean_reward, 4),
            "sem_reward": round(self.sem_reward, 4),
            "defect_rate": round(self.defect_rate, 4),
            "total_defects": self.defects,
            "time_saved_sec": round(self.time_saved, 1),
            "action_distribution": {
                action_names[a]: round(self.actions.get(a, 0) / total_a, 3)
                for a in [0, 1, 2]
            },
        }


class ABExperiment:
    """Running A/B experiment."""

    def __init__(self, name: str, split: float, description: str = ""):
        self.experiment_id = str(uuid.uuid4())[:8]
        self.name = name
        self.split = split
        self.description = description
        self.started_at = time.time()
        self.status = "running"
        self.a = VariantStats("control")
        self.b = VariantStats("challenger")
        self._rng = np.random.default_rng()

    def assign_variant(self) -> str:
        """Randomly assign this request to A or B."""
        return "b" if self._rng.random() < self.split else "a"

    def record(
        self, variant: str, action: int, reward: float,
        defect: bool, time_saved_sec: float,
    ):
        stats = self.b if variant == "b" else self.a
        stats.record(action, reward, defect, time_saved_sec)

    def winner(self) -> Optional[str]:
        """
        Determine winner using a simple two-sample t-test at p<0.05.
        Returns 'a', 'b', or None (inconclusive).
        """
        if self.a.n < 30 or self.b.n < 30:
            return None
        # Welch's t-test
        diff = self.b.mean_reward - self.a.mean_reward
        se = np.sqrt(self.a.sem_reward**2 + self.b.sem_reward**2)
        if se == 0:
            return None
        t_stat = diff / se
        # Approximate p-value (two-tailed) using normal distribution for large n
        # |t| > 1.96 → p < 0.05
        if abs(t_stat) < 1.96:
            return None
        return "b" if diff > 0 else "a"

    def to_dict(self) -> dict:
        w = self.winner()
        lift = (self.b.mean_reward - self.a.mean_reward) if self.a.mean_reward != 0 else 0
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "description": self.description,
            "status": self.status,
            "split": self.split,
            "started_at": self.started_at,
            "duration_sec": round(time.time() - self.started_at, 1),
            "winner": w,
            "lift_reward": round(lift, 4),
            "significant": w is not None,
            "control": self.a.to_dict(),
            "challenger": self.b.to_dict(),
        }


# ─── Manager ──────────────────────────────────────────────────────────────────

class ABTestManager:
    """
    Manages the active A/B experiment and routes traffic.

    The control agent (A) is always the currently deployed model.
    The challenger agent (B) is set via start_experiment().
    """

    def __init__(self):
        self._lock = Lock()
        self._experiment: Optional[ABExperiment] = None
        self._history: List[dict] = []
        self._control_agent = None    # set by server.py
        self._challenger_agent = None # set by start_experiment()

    def set_control(self, agent):
        """Register the production (control) agent."""
        with self._lock:
            self._control_agent = agent

    def start_experiment(
        self,
        challenger_agent,
        name: str,
        split: float = 0.5,
        description: str = "",
    ) -> str:
        """
        Start a new A/B experiment.
        Any running experiment is automatically concluded first.
        """
        with self._lock:
            if self._experiment and self._experiment.status == "running":
                self._conclude()
            self._challenger_agent = challenger_agent
            self._experiment = ABExperiment(name=name, split=split, description=description)
            return self._experiment.experiment_id

    def route(self, state: np.ndarray) -> Tuple[int, str, object]:
        """
        Route a single request to A or B.
        Returns (action, variant_name, agent_used).
        """
        with self._lock:
            if self._experiment is None or self._experiment.status != "running":
                # No active experiment — use control
                agent = self._control_agent
                if agent is None:
                    return 0, "control", None
                q = agent.get_q_values(state)
                return int(np.argmax(q)), "control", agent

            variant = self._experiment.assign_variant()
            agent = (
                self._challenger_agent if variant == "b" else self._control_agent
            )
            if agent is None:
                return 0, variant, None
            q = agent.get_q_values(state)
            return int(np.argmax(q)), variant, agent

    def record_outcome(
        self,
        variant: str,
        action: int,
        reward: float,
        defect: bool,
        time_saved_sec: float,
    ):
        with self._lock:
            if self._experiment and self._experiment.status == "running":
                self._experiment.record(variant, action, reward, defect, time_saved_sec)

    def conclude(self) -> Optional[dict]:
        with self._lock:
            return self._conclude()

    def _conclude(self) -> Optional[dict]:
        """Internal conclude — must be called with lock held."""
        if self._experiment is None:
            return None
        self._experiment.status = "concluded"
        result = self._experiment.to_dict()
        self._history.append(result)
        self._experiment = None
        self._challenger_agent = None
        return result

    def status(self) -> dict:
        with self._lock:
            active = self._experiment.to_dict() if self._experiment else None
            return {
                "active_experiment": active,
                "n_historical": len(self._history),
                "has_control": self._control_agent is not None,
                "has_challenger": self._challenger_agent is not None,
            }

    def history(self) -> List[dict]:
        with self._lock:
            return list(self._history)


# Global singleton
_manager = ABTestManager()


def get_manager() -> ABTestManager:
    return _manager


# ─── Routes ───────────────────────────────────────────────────────────────────

@router.post("/start", summary="Start an A/B experiment")
async def start_ab(req: ABStartRequest):
    """
    Start an A/B experiment using the currently loaded model as challenger.
    The control is always the model at data/best_model.json.
    """
    from api.server import _agent
    from models.dqn_agent import DQNAgent
    import os

    # Load challenger (same model type, different weights for demo)
    challenger = DQNAgent(state_dim=11, action_dim=3, epsilon_start=0.0)
    challenger_path = "data/final_model.json"
    if os.path.exists(challenger_path):
        challenger.load(challenger_path)
        challenger.epsilon = 0.0

    _manager.set_control(_agent)
    exp_id = _manager.start_experiment(
        challenger_agent=challenger,
        name=req.name,
        split=req.split,
        description=req.description,
    )
    return {
        "status": "started",
        "experiment_id": exp_id,
        "split": req.split,
        "control": "data/best_model.json",
        "challenger": challenger_path,
    }


@router.get("/status", summary="Current A/B experiment status")
async def ab_status():
    return _manager.status()


@router.get("/results", summary="Current A/B experiment results")
async def ab_results():
    status = _manager.status()
    if not status["active_experiment"]:
        return {"active": False, "history": _manager.history()}
    return {"active": True, **status["active_experiment"]}


@router.post("/conclude", summary="Conclude the active A/B experiment")
async def ab_conclude():
    result = _manager.conclude()
    if result is None:
        raise HTTPException(status_code=404, detail="No active experiment")
    return {"status": "concluded", **result}


@router.get("/history", summary="Past A/B experiment results")
async def ab_history():
    return {"experiments": _manager.history(), "total": len(_manager.history())}
