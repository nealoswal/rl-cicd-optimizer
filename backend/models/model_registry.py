"""
backend/models/model_registry.py

Versioned model registry with promote/rollback/compare support.

Every saved model gets a version tag, metadata, and evaluation metrics.
The registry tracks which version is "production", enabling safe rollbacks.

Usage:
    registry = ModelRegistry("data/registry")

    # Register a newly trained model
    version = registry.register(agent, metrics={"reward": 55.2}, tags=["dqn", "v2"])

    # Promote to production
    registry.promote(version)

    # Load production model into agent
    registry.load_production(agent)

    # Rollback if something goes wrong
    registry.rollback()

    # API: GET /registry/versions, POST /registry/promote/{version}
"""
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class ModelVersion:
    """Metadata for a single registered model version."""

    def __init__(
        self,
        version_id: str,
        path: str,
        metrics: Dict,
        tags: List[str],
        description: str = "",
    ):
        self.version_id  = version_id
        self.path        = path
        self.metrics     = metrics
        self.tags        = tags
        self.description = description
        self.registered_at = datetime.now(tz=timezone.utc).isoformat()
        self.status      = "registered"  # registered | staging | production | retired

    def to_dict(self) -> dict:
        return {
            "version_id":    self.version_id,
            "path":          self.path,
            "metrics":       self.metrics,
            "tags":          self.tags,
            "description":   self.description,
            "registered_at": self.registered_at,
            "status":        self.status,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ModelVersion":
        v = cls(
            version_id  = d["version_id"],
            path        = d["path"],
            metrics     = d.get("metrics", {}),
            tags        = d.get("tags", []),
            description = d.get("description", ""),
        )
        v.registered_at = d.get("registered_at", v.registered_at)
        v.status        = d.get("status", "registered")
        return v


class ModelRegistry:
    """
    Versioned model registry.

    Directory layout:
        registry/
            registry.json          ← index of all versions
            models/
                v{N}_{timestamp}/
                    model.json     ← network weights
                    meta.json      ← agent metadata (epsilon, train_step)
                    eval.json      ← evaluation metrics
    """

    def __init__(self, base_dir: str = "data/registry"):
        self.base     = Path(base_dir)
        self.models   = self.base / "models"
        self.base.mkdir(parents=True, exist_ok=True)
        self.models.mkdir(exist_ok=True)
        self._index_path = self.base / "registry.json"
        self._index      = self._load_index()

    # ── Index helpers ─────────────────────────────────────────────────────────

    def _load_index(self) -> dict:
        if self._index_path.exists():
            with open(self._index_path) as f:
                return json.load(f)
        return {
            "versions":           [],
            "production_version": None,
            "previous_version":   None,
            "total_registered":   0,
        }

    def _save_index(self):
        with open(self._index_path, "w") as f:
            json.dump(self._index, f, indent=2)

    def _next_version_id(self) -> str:
        n = self._index["total_registered"] + 1
        ts = int(time.time())
        return f"v{n:03d}_{ts}"

    # ── Registration ──────────────────────────────────────────────────────────

    def register(
        self,
        agent,
        metrics: Optional[Dict] = None,
        tags: Optional[List[str]] = None,
        description: str = "",
        eval_episodes: int = 0,
    ) -> str:
        """
        Register a trained agent. Returns the new version_id.

        Args:
            agent:          DQNAgent or DuelingDQNAgent
            metrics:        pre-computed evaluation metrics dict
            tags:           list of string tags (e.g. ['dqn', 'v2', 'high-lr'])
            description:    human-readable description
            eval_episodes:  if > 0, run evaluation and store results
        """
        version_id = self._next_version_id()
        model_dir  = self.models / version_id
        model_dir.mkdir(parents=True, exist_ok=True)

        # Save weights
        model_path = str(model_dir / "model.json")
        agent.online_net.save(model_path)

        # Save agent metadata
        meta = {
            "version_id": version_id,
            "epsilon":    agent.epsilon,
            "train_step": agent.train_step,
            "losses_tail": agent.losses[-20:] if agent.losses else [],
        }
        with open(model_dir / "meta.json", "w") as f:
            json.dump(meta, f)

        # Optional live evaluation
        eval_metrics = metrics or {}
        if eval_episodes > 0 and not metrics:
            eval_metrics = self._run_eval(agent, eval_episodes)

        with open(model_dir / "eval.json", "w") as f:
            json.dump(eval_metrics, f, indent=2)

        # Create version record
        version = ModelVersion(
            version_id  = version_id,
            path        = model_path,
            metrics     = eval_metrics,
            tags        = tags or [],
            description = description,
        )

        self._index["versions"].append(version.to_dict())
        self._index["total_registered"] += 1
        self._save_index()

        return version_id

    # ── Lifecycle management ──────────────────────────────────────────────────

    def promote(self, version_id: str) -> bool:
        """Promote a version to production. Previous production becomes 'previous'."""
        version = self._get_version(version_id)
        if version is None:
            raise ValueError(f"Version not found: {version_id}")

        # Retire current production
        curr_prod = self._index.get("production_version")
        if curr_prod:
            self._set_status(curr_prod, "retired")
            self._index["previous_version"] = curr_prod

        # Promote new version
        self._set_status(version_id, "production")
        self._index["production_version"] = version_id

        # Copy to well-known path for easy loading
        prod_path = self.base / "production_model.json"
        shutil.copy2(version["path"], prod_path)

        self._save_index()
        return True

    def rollback(self) -> Optional[str]:
        """Rollback to the previous production version."""
        prev = self._index.get("previous_version")
        if not prev:
            return None
        self.promote(prev)
        return prev

    def retire(self, version_id: str):
        """Mark a version as retired (keeps files, marks as inactive)."""
        self._set_status(version_id, "retired")
        self._save_index()

    def stage(self, version_id: str):
        """Mark a version as staging (testing before promotion)."""
        self._set_status(version_id, "staging")
        self._save_index()

    # ── Loading ───────────────────────────────────────────────────────────────

    def load_production(self, agent) -> Optional[str]:
        """Load the production model weights into agent. Returns version_id."""
        prod_path = self.base / "production_model.json"
        if prod_path.exists():
            agent.online_net.load(str(prod_path))
            agent.target_net.copy_weights_from(agent.online_net)
            return self._index.get("production_version")

        prod_id = self._index.get("production_version")
        if not prod_id:
            return None
        version = self._get_version(prod_id)
        if version:
            agent.online_net.load(version["path"])
            agent.target_net.copy_weights_from(agent.online_net)
        return prod_id

    def load_version(self, agent, version_id: str) -> bool:
        """Load a specific version into an agent."""
        version = self._get_version(version_id)
        if version is None:
            return False
        agent.online_net.load(version["path"])
        agent.target_net.copy_weights_from(agent.online_net)
        # Restore epsilon from meta
        meta_path = Path(version["path"]).parent / "meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            agent.epsilon = meta.get("epsilon", agent.epsilon)
        return True

    # ── Querying ──────────────────────────────────────────────────────────────

    def list_versions(
        self,
        status: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> List[dict]:
        versions = self._index["versions"]
        if status:
            versions = [v for v in versions if v["status"] == status]
        if tag:
            versions = [v for v in versions if tag in v.get("tags", [])]
        return sorted(versions, key=lambda v: v["registered_at"], reverse=True)

    def get_version(self, version_id: str) -> Optional[dict]:
        return self._get_version(version_id)

    def production_version(self) -> Optional[dict]:
        prod_id = self._index.get("production_version")
        if not prod_id:
            return None
        return self._get_version(prod_id)

    def leaderboard(self, metric: str = "reward", top_n: int = 10) -> List[dict]:
        """Return versions sorted by a given metric."""
        versions = [v for v in self._index["versions"]
                    if metric in v.get("metrics", {})]
        return sorted(
            versions,
            key=lambda v: v["metrics"].get(metric, float("-inf")),
            reverse=True,
        )[:top_n]

    def compare(self, version_ids: List[str]) -> List[dict]:
        """Return side-by-side comparison of specified versions."""
        return [v for v in self._index["versions"]
                if v["version_id"] in version_ids]

    def summary(self) -> dict:
        return {
            "total_versions":     self._index["total_registered"],
            "production":         self._index.get("production_version"),
            "previous":           self._index.get("previous_version"),
            "by_status": {
                s: sum(1 for v in self._index["versions"] if v["status"] == s)
                for s in ["registered", "staging", "production", "retired"]
            },
        }

    def print_leaderboard(self, metric: str = "reward", top_n: int = 10):
        board = self.leaderboard(metric=metric, top_n=top_n)
        print(f"\n  Model Registry Leaderboard (by {metric})")
        print(f"  {'─'*60}")
        print(f"  {'Version':<18} {'Status':<12} {metric:>10} {'Tags'}")
        print(f"  {'─'*60}")
        for v in board:
            prod_marker = " ◄ PROD" if v["status"] == "production" else ""
            print(
                f"  {v['version_id']:<18} {v['status']:<12} "
                f"{v['metrics'].get(metric, 0):>10.3f} "
                f"{', '.join(v.get('tags', []))}{prod_marker}"
            )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _get_version(self, version_id: str) -> Optional[dict]:
        for v in self._index["versions"]:
            if v["version_id"] == version_id:
                return v
        return None

    def _set_status(self, version_id: str, status: str):
        for v in self._index["versions"]:
            if v["version_id"] == version_id:
                v["status"] = status
                return

    def _run_eval(self, agent, n_episodes: int) -> dict:
        from env.cicd_env import CICDPipelineEnv
        from training.train import evaluate_policy
        env = CICDPipelineEnv(max_steps=200, seed=7777)
        saved_eps = agent.epsilon
        agent.epsilon = 0.0
        result = evaluate_policy(lambda s: agent.select_action(s), env, n_episodes)
        agent.epsilon = saved_eps
        return {
            "reward":          round(result["mean_reward"], 4),
            "defects_per_ep":  round(result["mean_defects"], 2),
            "time_saved_sec":  round(result["mean_time_saved_sec"], 1),
        }
