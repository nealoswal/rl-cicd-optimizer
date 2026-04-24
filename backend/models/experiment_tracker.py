"""
backend/models/experiment_tracker.py

Lightweight experiment tracking — no MLflow/W&B dependency required.
Tracks hyperparameter configs, training curves, and model checkpoints
in a local JSON registry. Provides comparison utilities.

Usage:
    tracker = ExperimentTracker("data/experiments")
    run_id = tracker.start_run(config={...}, tags=["dqn", "v1"])
    tracker.log_metric(run_id, "episode", 10, reward=45.2, epsilon=0.8)
    tracker.end_run(run_id, final_reward=55.1, model_path="data/best.json")
    tracker.compare_runs()
"""
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class ExperimentTracker:
    """
    Local JSON-based experiment tracker.

    Directory layout:
        experiments/
            registry.json           ← index of all runs
            runs/
                {run_id}.json       ← full run data (config + metrics)
            checkpoints/
                {run_id}_ep{N}.json ← model snapshots per run
    """

    def __init__(self, base_dir: str = "data/experiments"):
        self.base = Path(base_dir)
        self.runs_dir = self.base / "runs"
        self.ckpt_dir = self.base / "checkpoints"
        for d in [self.base, self.runs_dir, self.ckpt_dir]:
            d.mkdir(parents=True, exist_ok=True)
        self._registry_path = self.base / "registry.json"
        self._registry = self._load_registry()

    # ── Registry helpers ──────────────────────────────────────────────────────

    def _load_registry(self) -> Dict:
        if self._registry_path.exists():
            with open(self._registry_path) as f:
                return json.load(f)
        return {"runs": [], "best_run_id": None, "best_reward": None}

    def _save_registry(self):
        with open(self._registry_path, "w") as f:
            json.dump(self._registry, f, indent=2)

    def _load_run(self, run_id: str) -> Dict:
        path = self.runs_dir / f"{run_id}.json"
        with open(path) as f:
            return json.load(f)

    def _save_run(self, run_id: str, data: Dict):
        path = self.runs_dir / f"{run_id}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    # ── Public API ────────────────────────────────────────────────────────────

    def start_run(
        self,
        config: Dict[str, Any],
        tags: Optional[List[str]] = None,
        name: Optional[str] = None,
    ) -> str:
        """Create a new experiment run. Returns run_id."""
        run_id = str(uuid.uuid4())[:8]
        run = {
            "run_id":     run_id,
            "name":       name or f"run-{run_id}",
            "tags":       tags or [],
            "config":     config,
            "status":     "running",
            "started_at": datetime.now(tz=timezone.utc).isoformat(),
            "ended_at":   None,
            "metrics":    [],          # list of {episode, step, **values}
            "summary":    {},          # final aggregated metrics
            "model_path": None,
            "best_episode_reward": None,
        }
        self._save_run(run_id, run)
        self._registry["runs"].append({
            "run_id":     run_id,
            "name":       run["name"],
            "tags":       run["tags"],
            "status":     "running",
            "started_at": run["started_at"],
        })
        self._save_registry()
        return run_id

    def log_metric(
        self,
        run_id: str,
        episode: int,
        **values: float,
    ):
        """Append a metric point to a run."""
        run = self._load_run(run_id)
        entry = {"episode": episode, "wall_time": time.time(), **values}
        run["metrics"].append(entry)

        # Track best episode reward
        if "reward" in values:
            cur_best = run.get("best_episode_reward")
            if cur_best is None or values["reward"] > cur_best:
                run["best_episode_reward"] = values["reward"]

        self._save_run(run_id, run)

    def log_metrics_batch(self, run_id: str, metrics: List[Dict]):
        """Bulk-append metrics — faster for end-of-training upload."""
        run = self._load_run(run_id)
        run["metrics"].extend(metrics)
        if metrics:
            rewards = [m["reward"] for m in metrics if "reward" in m]
            if rewards:
                cur_best = run.get("best_episode_reward")
                batch_best = max(rewards)
                if cur_best is None or batch_best > cur_best:
                    run["best_episode_reward"] = batch_best
        self._save_run(run_id, run)

    def save_checkpoint(
        self,
        run_id: str,
        episode: int,
        agent,                  # DQNAgent or DuelingDQNAgent
        reward: float,
    ) -> str:
        """Save a model checkpoint tagged to this run + episode."""
        ckpt_path = str(self.ckpt_dir / f"{run_id}_ep{episode:04d}.json")
        agent.online_net.save(ckpt_path)
        run = self._load_run(run_id)
        run.setdefault("checkpoints", []).append({
            "episode":    episode,
            "reward":     round(reward, 4),
            "path":       ckpt_path,
            "saved_at":   datetime.now(tz=timezone.utc).isoformat(),
        })
        self._save_run(run_id, run)
        return ckpt_path

    def end_run(
        self,
        run_id: str,
        final_reward: float,
        model_path: Optional[str] = None,
        summary: Optional[Dict] = None,
    ):
        """Mark run complete and compute summary statistics."""
        run = self._load_run(run_id)
        run["status"]   = "completed"
        run["ended_at"] = datetime.now(tz=timezone.utc).isoformat()
        run["model_path"] = model_path

        # Compute summary from logged metrics
        if run["metrics"]:
            rewards = [m["reward"] for m in run["metrics"] if "reward" in m]
            losses  = [m["loss"]   for m in run["metrics"] if "loss"   in m]
            run["summary"] = {
                "n_episodes":      len(rewards),
                "mean_reward":     round(float(sum(rewards) / len(rewards)), 4) if rewards else None,
                "best_reward":     round(max(rewards), 4) if rewards else None,
                "final_20_reward": round(float(sum(rewards[-20:]) / min(len(rewards), 20)), 4) if rewards else None,
                "mean_loss":       round(float(sum(losses) / len(losses)), 6) if losses else None,
                **(summary or {}),
            }

        self._save_run(run_id, run)

        # Update registry
        for entry in self._registry["runs"]:
            if entry["run_id"] == run_id:
                entry["status"] = "completed"
                entry["final_reward"] = run["summary"].get("mean_reward")
                break

        # Track global best
        cur_best = self._registry.get("best_reward")
        final = run["summary"].get("final_20_reward")
        if final is not None and (cur_best is None or final > cur_best):
            self._registry["best_reward"]  = final
            self._registry["best_run_id"]  = run_id

        self._save_registry()

    def fail_run(self, run_id: str, reason: str):
        """Mark a run as failed."""
        run = self._load_run(run_id)
        run["status"]       = "failed"
        run["ended_at"]     = datetime.now(tz=timezone.utc).isoformat()
        run["fail_reason"]  = reason
        self._save_run(run_id, run)
        for entry in self._registry["runs"]:
            if entry["run_id"] == run_id:
                entry["status"] = "failed"
                break
        self._save_registry()

    # ── Analysis ──────────────────────────────────────────────────────────────

    def list_runs(self, tag: Optional[str] = None, status: Optional[str] = None) -> List[Dict]:
        """List all runs, optionally filtered by tag or status."""
        runs = self._registry["runs"]
        if tag:
            runs = [r for r in runs if tag in r.get("tags", [])]
        if status:
            runs = [r for r in runs if r.get("status") == status]
        return runs

    def get_run(self, run_id: str) -> Dict:
        """Get full run data including all metrics."""
        return self._load_run(run_id)

    def compare_runs(
        self,
        run_ids: Optional[List[str]] = None,
        top_n: int = 10,
    ) -> List[Dict]:
        """
        Compare runs by final_20_reward. Returns sorted leaderboard.
        If run_ids is None, compares all completed runs.
        """
        completed = [r for r in self._registry["runs"] if r.get("status") == "completed"]
        if run_ids:
            completed = [r for r in completed if r["run_id"] in run_ids]

        rows = []
        for entry in completed:
            run = self._load_run(entry["run_id"])
            rows.append({
                "run_id":       entry["run_id"],
                "name":         entry["name"],
                "tags":         entry.get("tags", []),
                "mean_reward":  run["summary"].get("mean_reward"),
                "best_reward":  run["summary"].get("best_reward"),
                "final_20":     run["summary"].get("final_20_reward"),
                "n_episodes":   run["summary"].get("n_episodes"),
                "config":       run.get("config", {}),
            })

        rows.sort(key=lambda r: r["final_20"] or -1e9, reverse=True)
        return rows[:top_n]

    def print_leaderboard(self, top_n: int = 10):
        """Print a formatted leaderboard to stdout."""
        rows = self.compare_runs(top_n=top_n)
        print(f"\n{'─'*70}")
        print(f"  EXPERIMENT LEADERBOARD — top {len(rows)} runs")
        print(f"{'─'*70}")
        print(f"  {'Run ID':<10} {'Name':<20} {'Mean R':>8} {'Best R':>8} {'Final20':>8} {'N ep':>6}")
        print(f"  {'─'*66}")
        for r in rows:
            print(
                f"  {r['run_id']:<10} {r['name']:<20} "
                f"{(r['mean_reward'] or 0):>8.2f} "
                f"{(r['best_reward'] or 0):>8.2f} "
                f"{(r['final_20'] or 0):>8.2f} "
                f"{(r['n_episodes'] or 0):>6}"
            )
        if self._registry.get("best_run_id"):
            print(f"\n  Overall best: run {self._registry['best_run_id']} "
                  f"(reward={self._registry['best_reward']:.2f})")

    def export_csv(self, run_id: str, output_path: str):
        """Export run metrics to CSV for analysis."""
        run = self._load_run(run_id)
        metrics = run["metrics"]
        if not metrics:
            print(f"No metrics for run {run_id}")
            return
        keys = sorted({k for m in metrics for k in m if k != "wall_time"})
        with open(output_path, "w") as f:
            f.write(",".join(keys) + "\n")
            for m in metrics:
                f.write(",".join(str(m.get(k, "")) for k in keys) + "\n")
        print(f"Exported {len(metrics)} rows → {output_path}")
