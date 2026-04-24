"""
backend/training/evaluate.py

Standalone evaluation module. Generates a detailed performance report
comparing DQN, Dueling DQN, and static baselines.

Usage:
    python3 backend/training/evaluate.py [--model data/best_model.json] [--episodes 100]
"""
import sys
import os
import json
import argparse
import numpy as np
from typing import Dict, List, Callable, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cicd_env import CICDPipelineEnv
from models.dqn_agent import DQNAgent
from models.dueling_dqn import DuelingDQNAgent
from training.train import (
    always_full_policy, always_partial_policy, risk_threshold_policy,
    evaluate_policy
)


# ─── Metrics collection ───────────────────────────────────────────────────────

class EpisodeCollector:
    """Runs a policy for n_episodes and collects per-step and per-episode metrics."""

    def __init__(self, env: CICDPipelineEnv, n_episodes: int = 50, seed: int = 0):
        self.env = env
        self.n_episodes = n_episodes
        self.seed = seed

    def run(self, policy_fn: Callable) -> Dict:
        ep_rewards, ep_defects, ep_time_saved = [], [], []
        ep_action_counts = [0, 0, 0]
        step_rewards: List[float] = []
        step_risks: List[float] = []

        for ep in range(self.n_episodes):
            state, _ = self.env.reset(seed=self.seed + ep)
            ep_r, ep_d, ep_t = 0.0, 0, 0.0
            done = False
            while not done:
                action = policy_fn(state)
                state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                ep_r += reward
                ep_d += int(info["defect_leaked"])
                ep_t += info["time_saved_sec"]
                ep_action_counts[action] += 1
                step_rewards.append(reward)
                step_risks.append(float(info["composite_risk"]))

            ep_rewards.append(ep_r)
            ep_defects.append(ep_d)
            ep_time_saved.append(ep_t)

        n_steps = sum(len([]) for _ in range(0)) or len(step_rewards)
        total_actions = sum(ep_action_counts)

        return {
            "mean_reward": float(np.mean(ep_rewards)),
            "std_reward": float(np.std(ep_rewards)),
            "median_reward": float(np.median(ep_rewards)),
            "min_reward": float(np.min(ep_rewards)),
            "max_reward": float(np.max(ep_rewards)),
            "mean_defects": float(np.mean(ep_defects)),
            "total_defects": int(np.sum(ep_defects)),
            "mean_time_saved_sec": float(np.mean(ep_time_saved)),
            "total_time_saved_min": float(np.sum(ep_time_saved) / 60),
            "action_distribution": {
                "skip": round(ep_action_counts[0] / max(total_actions, 1), 3),
                "partial": round(ep_action_counts[1] / max(total_actions, 1), 3),
                "full": round(ep_action_counts[2] / max(total_actions, 1), 3),
            },
            "mean_step_reward": float(np.mean(step_rewards)),
            "mean_risk_encountered": float(np.mean(step_risks)),
            "episode_rewards": ep_rewards,
        }


# ─── Risk-stratified evaluation ───────────────────────────────────────────────

def risk_stratified_eval(policy_fn: Callable, n_per_stratum: int = 30) -> Dict:
    """
    Evaluate policy performance separately on low-risk, medium-risk, and high-risk commits.
    """
    strata = {
        "low_risk":    (0.0, 0.33),
        "medium_risk": (0.33, 0.66),
        "high_risk":   (0.66, 1.0),
    }
    results = {}
    rng = np.random.default_rng(999)

    for stratum_name, (lo, hi) in strata.items():
        stratum_rewards = []
        stratum_defects = []

        for _ in range(n_per_stratum * 50):  # many commits per stratum
            # Sample state constrained to risk stratum
            state = np.array([
                float(np.clip(rng.exponential(0.2), 0, 1)),
                float(rng.uniform(lo, hi)),  # complexity → risk proxy
                float(rng.uniform(lo, hi)),  # file_type_risk
                float(1.0 - rng.uniform(lo, hi) * 0.7),  # dev success rate (inverse)
                float(rng.beta(3, 3)),
                float(np.clip(rng.uniform(lo, hi), 0, 1)),  # dev risk score
                float(np.clip(rng.poisson(3) / 10, 0, 1)),
                float(np.clip(rng.exponential(0.3), 0, 1)),
                float(rng.beta(4, 2)),
                float(np.clip(rng.exponential(0.5), 0, 1)),
                float(rng.uniform(0, 1)),
            ], dtype=np.float32)

            action = policy_fn(state)
            risk = (state[5] + state[1]) / 2
            is_high = risk > 0.5
            t_saved = (600.0 - [10, 180, 600][action]) / 600.0
            from env.cicd_env import CICDPipelineEnv
            leak_p = CICDPipelineEnv.DEFECT_LEAK_PROB[(is_high, action)]
            defect = rng.random() < leak_p
            reward = t_saved * 1.0 - (5.0 if defect else 0.0)
            stratum_rewards.append(reward)
            stratum_defects.append(int(defect))

        results[stratum_name] = {
            "mean_reward": float(np.mean(stratum_rewards)),
            "defect_rate": float(np.mean(stratum_defects)),
            "n_samples": len(stratum_rewards),
        }

    return results


# ─── Report generator ─────────────────────────────────────────────────────────

def generate_report(
    model_path: Optional[str] = None,
    n_episodes: int = 100,
    output_path: str = "data/evaluation_report.json",
    verbose: bool = True,
) -> Dict:
    """
    Full evaluation report across all policies.
    Saves JSON report and prints summary to stdout.
    """
    env = CICDPipelineEnv(max_steps=200, seed=42)
    collector = EpisodeCollector(env, n_episodes=n_episodes, seed=100)

    def sep(title=""):
        if verbose:
            print(f"\n{'─'*60}")
            if title:
                print(f"  {title}")
                print(f"{'─'*60}")

    sep("EVALUATION REPORT")
    if verbose:
        print(f"  Model:    {model_path or 'untrained (random)'}")
        print(f"  Episodes: {n_episodes}")
        print(f"  Env:      CICDPipelineEnv(max_steps=200)")

    # ── Load agents ───────────────────────────────────────────────────────────
    dqn_agent = DQNAgent(state_dim=11, action_dim=3, epsilon_start=0.0)
    if model_path and os.path.exists(model_path):
        dqn_agent.load(model_path)
        dqn_agent.epsilon = 0.0
        if verbose:
            print(f"\n  Loaded DQN model from {model_path}")
    else:
        if verbose:
            print(f"\n  WARNING: No model found at {model_path}. Using untrained agent.")

    # ── Collect all policy metrics ─────────────────────────────────────────────
    policies = {
        "dqn_agent": lambda s: dqn_agent.select_action(s),
        "always_full": always_full_policy,
        "always_partial": always_partial_policy,
        "risk_threshold": risk_threshold_policy,
        "random": lambda s: np.random.randint(3),
    }

    sep("Policy Comparison (Full Metrics)")
    all_metrics = {}

    header = f"  {'Policy':<20} {'Mean R':>8} {'Std R':>6} {'Defects/ep':>10} {'Time Saved':>12} {'Skip%':>6} {'Part%':>6} {'Full%':>6}"
    if verbose:
        print(header)
        print(f"  {'─'*80}")

    for name, fn in policies.items():
        m = collector.run(fn)
        all_metrics[name] = m
        dist = m["action_distribution"]
        if verbose:
            print(
                f"  {name:<20} "
                f"{m['mean_reward']:>8.2f} "
                f"{m['std_reward']:>6.2f} "
                f"{m['mean_defects']:>10.2f} "
                f"{m['mean_time_saved_sec']:>10.0f}s "
                f"{dist['skip']*100:>6.0f}% "
                f"{dist['partial']*100:>6.0f}% "
                f"{dist['full']*100:>6.0f}%"
            )

    # ── RL vs baselines ────────────────────────────────────────────────────────
    sep("Improvement vs Baselines")
    rl_r = all_metrics["dqn_agent"]["mean_reward"]
    for name in ["always_full", "always_partial", "risk_threshold", "random"]:
        base_r = all_metrics[name]["mean_reward"]
        if base_r != 0:
            pct = (rl_r - base_r) / abs(base_r) * 100
            sign = "+" if pct >= 0 else ""
            if verbose:
                print(f"  RL vs {name:<20}: {sign}{pct:.1f}%")

    # ── Risk-stratified evaluation ────────────────────────────────────────────
    sep("Risk-Stratified Performance")
    strat_results = {}
    for name, fn in {"dqn_agent": policies["dqn_agent"],
                     "risk_threshold": risk_threshold_policy,
                     "always_full": always_full_policy}.items():
        strat_results[name] = risk_stratified_eval(fn)

    if verbose:
        for stratum in ["low_risk", "medium_risk", "high_risk"]:
            print(f"\n  {stratum.replace('_', ' ').title()}:")
            for policy, sdata in strat_results.items():
                s = sdata[stratum]
                print(
                    f"    {policy:<20}: reward={s['mean_reward']:>6.3f}  "
                    f"defect_rate={s['defect_rate']:.3f}"
                )

    # ── Time savings summary ──────────────────────────────────────────────────
    sep("Time & Cost Savings (vs Always-Full)")
    rl_t = all_metrics["dqn_agent"]["mean_time_saved_sec"]
    if verbose:
        print(f"  RL Agent saves {rl_t:.0f}s/episode vs always-full baseline")
        hours_per_100ep = rl_t * 100 / 3600
        print(f"  Over 100 episodes: {hours_per_100ep:.1f} hours saved")
        # Assume CI runner costs ~$0.008/min (GitHub Actions Linux pricing)
        cost_saved_per_ep = rl_t / 60 * 0.008
        print(f"  Estimated cost saved: ${cost_saved_per_ep:.4f}/episode @ $0.008/min")

    # ── Compile full report ───────────────────────────────────────────────────
    report = {
        "metadata": {
            "model_path": model_path,
            "n_episodes": n_episodes,
            "env": "CICDPipelineEnv(max_steps=200)",
            "timestamp": __import__("datetime").datetime.utcnow().isoformat(),
        },
        "policy_metrics": all_metrics,
        "risk_stratified": strat_results,
        "summary": {
            "rl_vs_always_full_pct": round(
                (rl_r - all_metrics["always_full"]["mean_reward"]) /
                abs(all_metrics["always_full"]["mean_reward"]) * 100, 1
            ) if all_metrics["always_full"]["mean_reward"] != 0 else None,
            "rl_time_saved_per_ep_sec": round(rl_t, 1),
            "rl_defects_per_ep": round(all_metrics["dqn_agent"]["mean_defects"], 2),
        },
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    if verbose:
        sep()
        print(f"  Report saved → {output_path}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RL CI/CD agent")
    parser.add_argument("--model", default="data/best_model.json", help="Path to model JSON")
    parser.add_argument("--episodes", type=int, default=50, help="Evaluation episodes")
    parser.add_argument("--output", default="data/evaluation_report.json", help="Output path")
    args = parser.parse_args()

    generate_report(
        model_path=args.model,
        n_episodes=args.episodes,
        output_path=args.output,
        verbose=True,
    )
