"""
FastAPI Backend for RL CI/CD Optimizer.
Endpoints: simulate commits, run RL decisions, stream metrics, training control.
"""
import sys
import os
import json
import time
import logging
import asyncio
from datetime import datetime
from typing import List, Optional, Dict, Any

# FastAPI imports (install: pip install fastapi uvicorn)
from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import numpy as np

# Optional routers — imported lazily so server starts even without all deps
try:
    from api.webhook import router as webhook_router
    _webhook_available = True
except ImportError:
    _webhook_available = False

try:
    from api.metrics import router as metrics_router, record_decision as _record_metric, update_agent_metrics as _update_agent_metrics
    _metrics_available = True
except ImportError:
    _metrics_available = False

try:
    from api.ab_testing import router as ab_router, get_manager as _get_ab_manager
    _ab_available = True
except ImportError:
    _ab_available = False

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cicd_env import CICDPipelineEnv
from models.dqn_agent import DQNAgent
from training.train import train, evaluate_policy

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data/api.log"),
    ]
)
logger = logging.getLogger("rl-cicd-api")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="RL CI/CD Optimizer API",
    description="RL-Based Optimization for CI/CD Pipelines Using Dynamic Risk-Aware Scheduling",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount all available routers
if _webhook_available:
    app.include_router(webhook_router, prefix="/webhook", tags=["webhooks"])

if _metrics_available:
    app.include_router(metrics_router, tags=["monitoring"])

if _ab_available:
    app.include_router(ab_router, prefix="/ab", tags=["ab-testing"])

# ---------------------------------------------------------------------------
# Global State
# ---------------------------------------------------------------------------
_env = CICDPipelineEnv(max_steps=500)
_agent = DQNAgent(state_dim=11, action_dim=3)
_training_active = False
_training_results: Optional[Dict] = None
_commit_log: List[Dict] = []
_metrics_log: List[Dict] = []
_model_path = "data/best_model.json"

# Load model if exists
if os.path.exists(_model_path):
    try:
        _agent.load(_model_path)
        logger.info("Loaded model from %s", _model_path)
    except Exception as e:
        logger.warning("Could not load model: %s", e)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class CommitMetadata(BaseModel):
    lines_changed: float = Field(..., ge=0, le=1)
    file_complexity: float = Field(..., ge=0, le=1)
    file_type_risk: float = Field(..., ge=0, le=1)
    dev_success_rate: float = Field(..., ge=0, le=1)
    dev_commit_freq: float = Field(..., ge=0, le=1)
    dev_risk_score: float = Field(..., ge=0, le=1)
    queue_length: float = Field(..., ge=0, le=1)
    pipeline_latency: float = Field(..., ge=0, le=1)
    resource_utilization: float = Field(..., ge=0, le=1)
    time_since_last_fail: float = Field(..., ge=0, le=1)
    hour_of_day: float = Field(..., ge=0, le=1)


class TrainRequest(BaseModel):
    n_episodes: int = Field(default=300, ge=10, le=2000)
    lr: float = Field(default=1e-3, ge=1e-5, le=0.1)
    gamma: float = Field(default=0.99, ge=0.8, le=1.0)
    epsilon_decay: float = Field(default=0.995, ge=0.9, le=0.9999)
    batch_size: int = Field(default=64, ge=16, le=512)


class DecisionResponse(BaseModel):
    action: int
    action_name: str
    q_values: List[float]
    confidence: float
    epsilon: float
    reward_estimate: float
    commit_id: str
    timestamp: str


class PipelineStatusResponse(BaseModel):
    total_commits: int
    skip_count: int
    partial_count: int
    full_count: int
    total_time_saved_sec: float
    total_defects: int
    defect_rate: float
    avg_reward: float
    epsilon: float
    train_step: int


# ---------------------------------------------------------------------------
# Helper Utilities
# ---------------------------------------------------------------------------

ACTION_NAMES = {0: "Skip Testing", 1: "Partial Testing", 2: "Full Testing"}
TIME_COSTS = {0: 10.0, 1: 180.0, 2: 600.0}


def state_to_array(meta: CommitMetadata) -> np.ndarray:
    return np.array([
        meta.lines_changed, meta.file_complexity, meta.file_type_risk,
        meta.dev_success_rate, meta.dev_commit_freq, meta.dev_risk_score,
        meta.queue_length, meta.pipeline_latency, meta.resource_utilization,
        meta.time_since_last_fail, meta.hour_of_day,
    ], dtype=np.float32)


def log_decision(commit_id: str, action: int, reward: float, state: np.ndarray, q_vals):
    entry = {
        "commit_id": commit_id,
        "timestamp": datetime.utcnow().isoformat(),
        "action": action,
        "action_name": ACTION_NAMES[action],
        "reward_estimate": float(reward),
        "q_values": [float(q) for q in q_vals],
        "state_summary": {
            "risk_score": float(state[5]),
            "complexity": float(state[1]),
            "queue_length": float(state[6]),
        },
    }
    _commit_log.append(entry)
    if len(_commit_log) > 1000:
        _commit_log.pop(0)
    logger.info("Decision: commit=%s action=%s reward=%.3f", commit_id, ACTION_NAMES[action], reward)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": os.path.exists(_model_path)}


@app.post("/api/simulate_commit")
async def simulate_commit():
    """Generate a realistic synthetic commit using environment sampling."""
    state = _env._sample_state()
    commit_id = f"commit-{int(time.time() * 1000) % 100000:05d}"
    return {
        "commit_id": commit_id,
        "state": {
            "lines_changed": float(state[0]),
            "file_complexity": float(state[1]),
            "file_type_risk": float(state[2]),
            "dev_success_rate": float(state[3]),
            "dev_commit_freq": float(state[4]),
            "dev_risk_score": float(state[5]),
            "queue_length": float(state[6]),
            "pipeline_latency": float(state[7]),
            "resource_utilization": float(state[8]),
            "time_since_last_fail": float(state[9]),
            "hour_of_day": float(state[10]),
        },
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/api/decide", response_model=DecisionResponse)
async def make_decision(commit: CommitMetadata):
    """Run the RL agent on a given commit state and return the pipeline decision."""
    state = state_to_array(commit)
    q_values = _agent.get_q_values(state)
    action = int(np.argmax(q_values))

    # Estimate reward
    t_saved = (600.0 - TIME_COSTS[action]) / 600.0
    composite_risk = (state[5] + state[1]) / 2.0
    is_high_risk = composite_risk > 0.5
    leak_prob = CICDPipelineEnv.DEFECT_LEAK_PROB[(is_high_risk, action)]
    expected_reward = t_saved * 1.0 - leak_prob * 5.0

    commit_id = f"commit-{int(time.time() * 1000) % 100000:05d}"
    softmax_q = np.exp(q_values - q_values.max())
    confidence = float(softmax_q.max() / softmax_q.sum())

    log_decision(commit_id, action, expected_reward, state, q_values)

    return DecisionResponse(
        action=action,
        action_name=ACTION_NAMES[action],
        q_values=[float(q) for q in q_values],
        confidence=confidence,
        epsilon=_agent.epsilon,
        reward_estimate=float(expected_reward),
        commit_id=commit_id,
        timestamp=datetime.utcnow().isoformat(),
    )


@app.get("/api/pipeline_status", response_model=PipelineStatusResponse)
async def pipeline_status():
    """Aggregate pipeline performance metrics."""
    total = len(_commit_log)
    skip = sum(1 for c in _commit_log if c["action"] == 0)
    partial = sum(1 for c in _commit_log if c["action"] == 1)
    full = sum(1 for c in _commit_log if c["action"] == 2)

    time_saved = sum(
        (600.0 - TIME_COSTS[c["action"]]) for c in _commit_log
    )
    defects = sum(
        1 for c in _commit_log
        if c["reward_estimate"] < -4.0  # proxy for defect leak
    )
    avg_r = float(np.mean([c["reward_estimate"] for c in _commit_log])) if _commit_log else 0.0

    return PipelineStatusResponse(
        total_commits=total,
        skip_count=skip,
        partial_count=partial,
        full_count=full,
        total_time_saved_sec=float(time_saved),
        total_defects=defects,
        defect_rate=defects / max(total, 1),
        avg_reward=avg_r,
        epsilon=_agent.epsilon,
        train_step=_agent.train_step,
    )


@app.get("/api/commit_log")
async def commit_log(limit: int = 50):
    """Recent commit decisions log."""
    return {"commits": _commit_log[-limit:], "total": len(_commit_log)}


@app.post("/api/train")
async def start_training(req: TrainRequest, background_tasks: BackgroundTasks):
    """Kick off background training."""
    global _training_active
    if _training_active:
        raise HTTPException(status_code=409, detail="Training already in progress")
    _training_active = True

    def run_training():
        global _training_results, _training_active
        try:
            results = train(
                n_episodes=req.n_episodes,
                lr=req.lr,
                gamma=req.gamma,
                epsilon_decay=req.epsilon_decay,
                batch_size=req.batch_size,
                checkpoint_dir="data",
                verbose=True,
            )
            _training_results = results
            if os.path.exists("data/best_model.json"):
                _agent.load("data/best_model.json")
                logger.info("Loaded newly trained model")
        except Exception as e:
            logger.error("Training failed: %s", e)
        finally:
            _training_active = False

    background_tasks.add_task(run_training)
    return {"status": "training_started", "n_episodes": req.n_episodes}


@app.get("/api/training_results")
async def get_training_results():
    """Return latest training results if available."""
    if _training_results is None:
        # Try loading from disk
        if os.path.exists("data/training_results.json"):
            with open("data/training_results.json") as f:
                return json.load(f)
        raise HTTPException(status_code=404, detail="No training results found")
    return _training_results


@app.get("/api/training_status")
async def training_status():
    return {
        "active": _training_active,
        "has_results": _training_results is not None or os.path.exists("data/training_results.json"),
    }


@app.post("/api/load_model")
async def load_model(path: str = "data/best_model.json"):
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Model not found: {path}")
    _agent.load(path)
    return {"status": "loaded", "path": path, "epsilon": _agent.epsilon}
