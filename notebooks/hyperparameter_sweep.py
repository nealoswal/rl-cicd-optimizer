"""
notebooks/hyperparameter_sweep.py

Grid search over key DQN hyperparameters.
Runs multiple training seeds per configuration and reports mean ± std.

Usage:
    python3 notebooks/hyperparameter_sweep.py [--quick]

The --quick flag reduces episodes and configurations for fast validation.
"""
import sys
import os
import json
import time
import itertools
from typing import Dict, List, Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import numpy as np
from env.cicd_env import CICDPipelineEnv
from models.dqn_agent import DQNAgent
from training.train import evaluate_policy


def run_config(config: Dict[str, Any], n_episodes: int, n_seeds: int = 3) -> Dict:
    """Run a single hyperparameter configuration across n_seeds."""
    seed_rewards = []
    seed_defects = []

    for seed in range(n_seeds):
        env = CICDPipelineEnv(max_steps=100, seed=seed * 100)
        agent = DQNAgent(
            state_dim=11, action_dim=3,
            lr=config["lr"],
            gamma=config["gamma"],
            epsilon_decay=config["epsilon_decay"],
            batch_size=config["batch_size"],
            buffer_size=2000,
            target_update_freq=config["target_update_freq"],
            seed=seed,
        )

        ep_reward = 0.0
        for episode in range(n_episodes):
            state, _ = env.reset(seed=episode + seed * 1000)
            done = False
            while not done:
                action = agent.select_action(state)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                agent.store(state, action, reward, next_state, done)
                agent.update()
                state = next_state
                ep_reward += reward

        # Evaluate with greedy policy (epsilon=0)
        agent.epsilon = 0.0
        eval_env = CICDPipelineEnv(max_steps=100, seed=999)
        result = evaluate_policy(
            lambda s: agent.select_action(s), eval_env, n_episodes=15, seed=777 + seed
        )
        seed_rewards.append(result["mean_reward"])
        seed_defects.append(result["mean_defects"])

    return {
        "config": config,
        "mean_reward": float(np.mean(seed_rewards)),
        "std_reward": float(np.std(seed_rewards)),
        "mean_defects": float(np.mean(seed_defects)),
        "std_defects": float(np.std(seed_defects)),
        "seed_rewards": seed_rewards,
    }


def run_sweep(quick: bool = False) -> List[Dict]:
    """Execute a grid search over hyperparameter combinations."""

    if quick:
        grid = {
            "lr":               [1e-3, 3e-3],
            "gamma":            [0.95, 0.99],
            "epsilon_decay":    [0.99, 0.995],
            "batch_size":       [32, 64],
            "target_update_freq": [50, 100],
        }
        n_episodes = 30
        n_seeds = 2
    else:
        grid = {
            "lr":               [1e-4, 5e-4, 1e-3, 3e-3],
            "gamma":            [0.9, 0.95, 0.99],
            "epsilon_decay":    [0.99, 0.995, 0.999],
            "batch_size":       [32, 64, 128],
            "target_update_freq": [50, 100, 200],
        }
        n_episodes = 80
        n_seeds = 3

    keys = list(grid.keys())
    values = list(grid.values())
    configs = [dict(zip(keys, combo)) for combo in itertools.product(*values)]

    print(f"  Sweep: {len(configs)} configurations × {n_seeds} seeds × {n_episodes} episodes")
    print(f"  Total training runs: {len(configs) * n_seeds}")
    print()

    results = []
    t0 = time.time()

    for i, config in enumerate(configs):
        result = run_config(config, n_episodes=n_episodes, n_seeds=n_seeds)
        results.append(result)
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(configs) - i - 1)
        print(
            f"  [{i+1:3d}/{len(configs)}] "
            f"lr={config['lr']:.0e} γ={config['gamma']} "
            f"ε_d={config['epsilon_decay']} bs={config['batch_size']} "
            f"sync={config['target_update_freq']} | "
            f"R={result['mean_reward']:6.2f}±{result['std_reward']:.2f} "
            f"ETA {eta:.0f}s"
        )

    return results


def analyze_sweep(results: List[Dict]) -> Dict:
    """Find best configs, compute sensitivity analysis."""
    # Sort by mean reward
    results.sort(key=lambda r: r["mean_reward"], reverse=True)

    best = results[0]
    worst = results[-1]

    # Marginal effect of each hyperparameter
    param_effects = {}
    all_params = list(results[0]["config"].keys())
    for param in all_params:
        values = list(set(r["config"][param] for r in results))
        effects = {}
        for val in sorted(values):
            same_val = [r for r in results if r["config"][param] == val]
            effects[val] = {
                "mean_reward": float(np.mean([r["mean_reward"] for r in same_val])),
                "n": len(same_val),
            }
        param_effects[param] = effects

    return {
        "best": best,
        "worst": worst,
        "top_5": results[:5],
        "param_effects": param_effects,
        "n_configs": len(results),
    }


def print_analysis(analysis: Dict):
    print(f"\n{'─'*60}")
    print("  SWEEP RESULTS — TOP 5 CONFIGURATIONS")
    print(f"{'─'*60}")
    for i, r in enumerate(analysis["top_5"]):
        cfg = r["config"]
        print(
            f"\n  #{i+1} — Reward: {r['mean_reward']:.3f} ± {r['std_reward']:.3f}"
        )
        for k, v in cfg.items():
            print(f"    {k:<22}: {v}")

    print(f"\n{'─'*60}")
    print("  MARGINAL HYPERPARAMETER EFFECTS")
    print(f"{'─'*60}")
    for param, effects in analysis["param_effects"].items():
        print(f"\n  {param}:")
        for val, stats in effects.items():
            print(f"    {val!s:<12} → mean_reward = {stats['mean_reward']:6.2f}")

    print(f"\n{'─'*60}")
    print(f"  Best config reward:  {analysis['best']['mean_reward']:.3f}")
    print(f"  Worst config reward: {analysis['worst']['mean_reward']:.3f}")
    gain = analysis['best']['mean_reward'] - analysis['worst']['mean_reward']
    print(f"  Best - Worst:        {gain:.3f} ({gain/abs(analysis['worst']['mean_reward'])*100:.1f}%)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run a small sweep for testing")
    args = parser.parse_args()

    print(f"\n{'═'*60}")
    print("  HYPERPARAMETER SWEEP — RL CI/CD OPTIMIZER")
    print(f"{'═'*60}\n")

    results = run_sweep(quick=args.quick)
    analysis = analyze_sweep(results)
    print_analysis(analysis)

    out_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'sweep_results.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Save results (exclude episode_rewards lists for size)
    slim = [{**r, "seed_rewards": [round(x, 3) for x in r["seed_rewards"]]}
            for r in results]
    with open(out_path, "w") as f:
        json.dump({"results": slim, "analysis": {
            "best_config": analysis["best"]["config"],
            "best_reward": analysis["best"]["mean_reward"],
            "param_effects": analysis["param_effects"],
        }}, f, indent=2)

    print(f"\n  Sweep results saved → {out_path}")
