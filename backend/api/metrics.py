"""
backend/api/metrics.py

Prometheus-compatible metrics endpoint for the RL CI/CD Optimizer.
Exposes all key operational metrics in text exposition format.

Mount on the FastAPI app:
    from api.metrics import router as metrics_router, update_metrics
    app.include_router(metrics_router)

Then scrape with Prometheus at: GET /metrics

Metrics exposed:
  rl_cicd_commits_total{action}          Counter — commits by action taken
  rl_cicd_defects_total                  Counter — production defect leaks
  rl_cicd_time_saved_seconds_total       Counter — cumulative time saved
  rl_cicd_reward_episode                 Gauge   — latest episode reward
  rl_cicd_epsilon                        Gauge   — current exploration rate
  rl_cicd_q_value{action}               Gauge   — current Q-values
  rl_cicd_train_steps_total              Counter — optimizer steps
  rl_cicd_replay_buffer_size             Gauge   — replay buffer occupancy
  rl_cicd_decision_latency_seconds       Histogram — API latency
  rl_cicd_api_requests_total{endpoint,status} Counter — HTTP traffic
"""
import time
from collections import defaultdict
from threading import Lock
from typing import Dict, List, Optional

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse


router = APIRouter()

# ─── In-memory metric store ───────────────────────────────────────────────────

class MetricStore:
    """Thread-safe in-memory metric store with Prometheus text serialization."""

    def __init__(self):
        self._lock = Lock()
        # Counters
        self.commits_by_action: Dict[int, int] = {0: 0, 1: 0, 2: 0}
        self.defects_total: int = 0
        self.time_saved_total: float = 0.0
        self.train_steps_total: int = 0
        self.api_requests: Dict[str, int] = defaultdict(int)  # "GET /api/decide 200" → count
        # Gauges
        self.epsilon: float = 1.0
        self.episode_reward: float = 0.0
        self.q_values: List[float] = [0.0, 0.0, 0.0]
        self.replay_buffer_size: int = 0
        self.episodes_total: int = 0
        self.avg_reward_20ep: float = 0.0
        # Histogram buckets for decision latency (seconds)
        self._latency_buckets = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, float("inf")]
        self._latency_counts: List[int] = [0] * len(self._latency_buckets)
        self._latency_sum: float = 0.0
        self._latency_total: int = 0

    def record_decision(self, action: int, defect: bool, time_saved: float, latency_sec: float):
        with self._lock:
            self.commits_by_action[action] = self.commits_by_action.get(action, 0) + 1
            if defect:
                self.defects_total += 1
            self.time_saved_total += time_saved
            self._record_latency(latency_sec)

    def _record_latency(self, latency: float):
        self._latency_sum += latency
        self._latency_total += 1
        for i, bound in enumerate(self._latency_buckets):
            if latency <= bound:
                self._latency_counts[i] += 1

    def update_agent(
        self,
        epsilon: float,
        q_values: List[float],
        train_steps: int,
        buffer_size: int,
        episode_reward: float,
        episodes: int,
        avg_reward_20ep: float,
    ):
        with self._lock:
            self.epsilon = epsilon
            self.q_values = list(q_values)
            self.train_steps_total = train_steps
            self.replay_buffer_size = buffer_size
            self.episode_reward = episode_reward
            self.episodes_total = episodes
            self.avg_reward_20ep = avg_reward_20ep

    def record_api_request(self, method: str, endpoint: str, status: int):
        key = f"{method} {endpoint} {status}"
        with self._lock:
            self.api_requests[key] += 1

    def to_prometheus_text(self) -> str:
        """Serialize all metrics to Prometheus text exposition format."""
        lines: List[str] = []
        now_ms = int(time.time() * 1000)

        def gauge(name: str, value: float, help_text: str, labels: str = ""):
            label_str = f"{{{labels}}}" if labels else ""
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name}{label_str} {value:.6f} {now_ms}")

        def counter(name: str, value: float, help_text: str, labels: str = ""):
            label_str = f"{{{labels}}}" if labels else ""
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} counter")
            lines.append(f"{name}{label_str} {value:.0f} {now_ms}")

        with self._lock:
            # ── Commit counters ───────────────────────────────────────────────
            lines.append("# HELP rl_cicd_commits_total Total pipeline decisions by action")
            lines.append("# TYPE rl_cicd_commits_total counter")
            action_names = {0: "skip", 1: "partial", 2: "full"}
            for action, count in self.commits_by_action.items():
                lines.append(
                    f'rl_cicd_commits_total{{action="{action_names[action]}"}} {count} {now_ms}'
                )

            # ── Defects ───────────────────────────────────────────────────────
            counter("rl_cicd_defects_total", self.defects_total,
                    "Total defects leaked to production")

            # ── Time saved ────────────────────────────────────────────────────
            counter("rl_cicd_time_saved_seconds_total", self.time_saved_total,
                    "Cumulative CI/CD time saved vs always-full baseline (seconds)")

            # ── Agent gauges ──────────────────────────────────────────────────
            gauge("rl_cicd_epsilon", self.epsilon,
                  "Current exploration rate (epsilon-greedy)")
            gauge("rl_cicd_episode_reward", self.episode_reward,
                  "Latest episode total reward")
            gauge("rl_cicd_avg_reward_20ep", self.avg_reward_20ep,
                  "Moving average reward over last 20 episodes")
            gauge("rl_cicd_episodes_total", float(self.episodes_total),
                  "Total training episodes completed")

            # ── Q-values ──────────────────────────────────────────────────────
            lines.append("# HELP rl_cicd_q_value Current Q-value estimate per action")
            lines.append("# TYPE rl_cicd_q_value gauge")
            for i, (name, qv) in enumerate(
                zip(["skip", "partial", "full"], self.q_values)
            ):
                lines.append(
                    f'rl_cicd_q_value{{action="{name}"}} {qv:.6f} {now_ms}'
                )

            # ── Training ──────────────────────────────────────────────────────
            counter("rl_cicd_train_steps_total", self.train_steps_total,
                    "Total Adam optimizer update steps")
            gauge("rl_cicd_replay_buffer_size", float(self.replay_buffer_size),
                  "Current replay buffer occupancy")

            # ── Decision latency histogram ────────────────────────────────────
            lines.append("# HELP rl_cicd_decision_latency_seconds Decision API latency")
            lines.append("# TYPE rl_cicd_decision_latency_seconds histogram")
            cumulative = 0
            for count, bound in zip(self._latency_counts, self._latency_buckets):
                cumulative += count
                bound_str = "+Inf" if bound == float("inf") else f"{bound:.3f}"
                lines.append(
                    f'rl_cicd_decision_latency_seconds_bucket{{le="{bound_str}"}} {cumulative} {now_ms}'
                )
            lines.append(
                f"rl_cicd_decision_latency_seconds_sum {self._latency_sum:.6f} {now_ms}"
            )
            lines.append(
                f"rl_cicd_decision_latency_seconds_count {self._latency_total} {now_ms}"
            )

            # ── API request counters ──────────────────────────────────────────
            lines.append("# HELP rl_cicd_api_requests_total HTTP requests by endpoint and status")
            lines.append("# TYPE rl_cicd_api_requests_total counter")
            for key, count in self.api_requests.items():
                method, endpoint, status = key.split(" ", 2)
                lines.append(
                    f'rl_cicd_api_requests_total{{method="{method}",'
                    f'endpoint="{endpoint}",status="{status}"}} {count} {now_ms}'
                )

        return "\n".join(lines) + "\n"


# Global singleton
_store = MetricStore()


def get_store() -> MetricStore:
    return _store


# ─── Convenience update functions (called from server.py) ─────────────────────

def record_decision(action: int, defect: bool, time_saved_sec: float, latency_sec: float):
    _store.record_decision(action, defect, time_saved_sec, latency_sec)


def update_agent_metrics(
    epsilon: float,
    q_values: List[float],
    train_steps: int,
    buffer_size: int,
    episode_reward: float = 0.0,
    episodes: int = 0,
    avg_reward_20ep: float = 0.0,
):
    _store.update_agent(
        epsilon, q_values, train_steps, buffer_size,
        episode_reward, episodes, avg_reward_20ep,
    )


def record_request(method: str, endpoint: str, status: int):
    _store.record_api_request(method, endpoint, status)


# ─── Endpoint ─────────────────────────────────────────────────────────────────

@router.get(
    "/metrics",
    response_class=PlainTextResponse,
    summary="Prometheus metrics",
    description="Exposes all operational metrics in Prometheus text exposition format.",
    tags=["monitoring"],
)
async def prometheus_metrics():
    return PlainTextResponse(
        content=_store.to_prometheus_text(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get(
    "/metrics/json",
    summary="Metrics as JSON",
    tags=["monitoring"],
)
async def metrics_json():
    """Same metrics as /metrics but in JSON format for easy consumption."""
    with _store._lock:
        return {
            "commits": {
                "skip": _store.commits_by_action.get(0, 0),
                "partial": _store.commits_by_action.get(1, 0),
                "full": _store.commits_by_action.get(2, 0),
                "total": sum(_store.commits_by_action.values()),
            },
            "defects_total": _store.defects_total,
            "time_saved_total_sec": round(_store.time_saved_total, 1),
            "agent": {
                "epsilon": round(_store.epsilon, 6),
                "q_values": [round(q, 4) for q in _store.q_values],
                "train_steps": _store.train_steps_total,
                "replay_buffer_size": _store.replay_buffer_size,
                "episodes": _store.episodes_total,
                "episode_reward": round(_store.episode_reward, 4),
                "avg_reward_20ep": round(_store.avg_reward_20ep, 4),
            },
            "api": dict(_store.api_requests),
            "latency": {
                "sum_sec": round(_store._latency_sum, 6),
                "count": _store._latency_total,
                "mean_ms": round(
                    _store._latency_sum / max(_store._latency_total, 1) * 1000, 2
                ),
            },
        }
