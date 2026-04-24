"""
backend/api/logger.py

Structured JSON logging for the RL CI/CD Optimizer.
Every pipeline decision, training step, and system event gets a
machine-readable log entry — suitable for ingestion by Datadog,
Elasticsearch, CloudWatch, or any log aggregation tool.

Usage:
    from api.logger import StructuredLogger
    log = StructuredLogger("rl-cicd.decisions")
    log.decision(commit_id="abc123", action=1, reward=0.7, ...)
"""
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional
from logging.handlers import RotatingFileHandler


# ─── JSON formatter ───────────────────────────────────────────────────────────

class JSONFormatter(logging.Formatter):
    """Formats every log record as a single-line JSON object."""

    LEVEL_MAP = {
        logging.DEBUG:    "debug",
        logging.INFO:     "info",
        logging.WARNING:  "warning",
        logging.ERROR:    "error",
        logging.CRITICAL: "critical",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "ts":      datetime.now(tz=timezone.utc).isoformat(),
            "level":   self.LEVEL_MAP.get(record.levelno, "info"),
            "logger":  record.name,
            "msg":     record.getMessage(),
        }

        # Merge any extra fields passed via extra={...}
        for key, val in record.__dict__.items():
            if key.startswith("_") or key in (
                "name", "msg", "args", "levelname", "levelno", "pathname",
                "filename", "module", "exc_info", "exc_text", "stack_info",
                "lineno", "funcName", "created", "msecs", "relativeCreated",
                "thread", "threadName", "processName", "process", "message",
            ):
                continue
            payload[key] = val

        # Exception info
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


# ─── Log directory setup ──────────────────────────────────────────────────────

LOG_DIR = Path(os.getenv("LOG_DIR", "data/logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)


def _make_handler(filename: str, max_mb: int = 10, backups: int = 5) -> RotatingFileHandler:
    handler = RotatingFileHandler(
        LOG_DIR / filename,
        maxBytes=max_mb * 1024 * 1024,
        backupCount=backups,
        encoding="utf-8",
    )
    handler.setFormatter(JSONFormatter())
    return handler


def _make_stream_handler() -> logging.StreamHandler:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    return handler


# ─── StructuredLogger ─────────────────────────────────────────────────────────

class StructuredLogger:
    """
    Domain-specific logger with structured event methods.
    Each method emits a JSON log record with guaranteed fields.
    """

    def __init__(self, name: str, log_file: Optional[str] = None, level: int = logging.INFO):
        self._logger = logging.getLogger(name)
        if not self._logger.handlers:
            self._logger.setLevel(level)
            self._logger.addHandler(_make_stream_handler())
            fname = log_file or f"{name.replace('.', '_')}.jsonl"
            self._logger.addHandler(_make_handler(fname))
            self._logger.propagate = False

    # ── Domain events ─────────────────────────────────────────────────────────

    def decision(
        self,
        commit_id: str,
        action: int,
        action_name: str,
        reward_estimate: float,
        q_values: list,
        composite_risk: float,
        epsilon: float,
        confidence: float,
        source: str = "api",
        **extra,
    ):
        """Log a pipeline scheduling decision."""
        self._logger.info(
            "pipeline.decision",
            extra={
                "event":          "pipeline.decision",
                "commit_id":      commit_id,
                "action":         action,
                "action_name":    action_name,
                "reward_estimate": round(reward_estimate, 4),
                "q_values":       [round(q, 4) for q in q_values],
                "composite_risk": round(composite_risk, 4),
                "epsilon":        round(epsilon, 6),
                "confidence":     round(confidence, 4),
                "source":         source,
                **extra,
            },
        )

    def training_step(
        self,
        episode: int,
        step: int,
        loss: float,
        epsilon: float,
        reward: float,
        defects: int,
        time_saved_sec: float,
        **extra,
    ):
        """Log a single training step."""
        self._logger.debug(
            "training.step",
            extra={
                "event":          "training.step",
                "episode":        episode,
                "step":           step,
                "loss":           round(loss, 6),
                "epsilon":        round(epsilon, 6),
                "reward":         round(reward, 4),
                "defects":        defects,
                "time_saved_sec": round(time_saved_sec, 1),
                **extra,
            },
        )

    def episode_complete(
        self,
        episode: int,
        total_reward: float,
        total_defects: int,
        total_time_saved: float,
        action_counts: list,
        epsilon: float,
        is_best: bool = False,
        **extra,
    ):
        """Log end-of-episode summary."""
        self._logger.info(
            "training.episode",
            extra={
                "event":            "training.episode",
                "episode":          episode,
                "total_reward":     round(total_reward, 4),
                "total_defects":    total_defects,
                "time_saved_sec":   round(total_time_saved, 1),
                "action_counts":    action_counts,
                "epsilon":          round(epsilon, 6),
                "is_best_episode":  is_best,
                **extra,
            },
        )

    def model_saved(self, path: str, episode: int, reward: float, **extra):
        """Log model checkpoint event."""
        self._logger.info(
            "model.saved",
            extra={
                "event":   "model.saved",
                "path":    path,
                "episode": episode,
                "reward":  round(reward, 4),
                **extra,
            },
        )

    def model_loaded(self, path: str, epsilon: float, train_step: int, **extra):
        """Log model load event."""
        self._logger.info(
            "model.loaded",
            extra={
                "event":      "model.loaded",
                "path":       path,
                "epsilon":    round(epsilon, 6),
                "train_step": train_step,
                **extra,
            },
        )

    def webhook_received(
        self,
        source: str,
        ref: str,
        n_commits: int,
        commit_id: str,
        action: int,
        action_name: str,
        composite_risk: float,
        **extra,
    ):
        """Log incoming webhook event."""
        self._logger.info(
            "webhook.received",
            extra={
                "event":          "webhook.received",
                "source":         source,
                "ref":            ref,
                "n_commits":      n_commits,
                "commit_id":      commit_id,
                "action":         action,
                "action_name":    action_name,
                "composite_risk": round(composite_risk, 4),
                **extra,
            },
        )

    def api_request(
        self,
        method: str,
        path: str,
        status: int,
        duration_ms: float,
        **extra,
    ):
        """Log API request."""
        level = logging.WARNING if status >= 400 else logging.INFO
        self._logger.log(
            level,
            "api.request",
            extra={
                "event":       "api.request",
                "method":      method,
                "path":        path,
                "status":      status,
                "duration_ms": round(duration_ms, 2),
                **extra,
            },
        )

    def system_metric(self, metric_name: str, value: float, unit: str = "", **extra):
        """Emit a numeric system metric."""
        self._logger.info(
            "system.metric",
            extra={
                "event":       "system.metric",
                "metric_name": metric_name,
                "value":       value,
                "unit":        unit,
                **extra,
            },
        )

    def error(self, msg: str, exc: Optional[Exception] = None, **extra):
        """Log an error with optional exception."""
        self._logger.error(
            msg,
            exc_info=exc is not None,
            extra={"event": "error", **extra},
        )

    # ── Convenience passthrough ────────────────────────────────────────────────
    def info(self, msg: str, **extra):
        self._logger.info(msg, extra=extra)

    def debug(self, msg: str, **extra):
        self._logger.debug(msg, extra=extra)

    def warning(self, msg: str, **extra):
        self._logger.warning(msg, extra=extra)


# ─── Module-level loggers ─────────────────────────────────────────────────────

decisions_log = StructuredLogger("rl-cicd.decisions", "decisions.jsonl")
training_log  = StructuredLogger("rl-cicd.training",  "training.jsonl", level=logging.DEBUG)
webhook_log   = StructuredLogger("rl-cicd.webhooks",  "webhooks.jsonl")
system_log    = StructuredLogger("rl-cicd.system",    "system.jsonl")
