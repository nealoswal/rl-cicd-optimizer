#!/usr/bin/env python3
"""
notebooks/analysis.py — Training analysis and visualization.
Run after training to generate performance plots and comparison data.
Usage: python3 notebooks/analysis.py
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import numpy as np
from env.cicd_env import CICDPipelineEnv
from models.dqn_agent import DQNAgent
from training.train import train, evaluate_policy, always_full_policy, \
    always_partial_policy, risk_threshold_policy


def moving_average(data, window=10):
    if len(data) < window:
        return data
    return [np.mean(data[max(0, i-window):i+1]) for i in range(len(data))]


def print_section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


def run_analysis():
    results_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'training_results.json')

    if os.path.exists(results_path):
        print("Loading existing training results...")
        with open(results_path) as f:
            results = json.load(f)
    else:
        print("No saved results found. Running training (100 episodes)...")
        results = train(n_episodes=100, max_steps=200, verbose=True,
                        checkpoint_dir=os.path.join(os.path.dirname(__file__), '..', 'data'))

    training = results['training']
    evaluation = results['evaluation']

    # ─── Training Curve Analysis ─────────────────────────────────────────────
    print_section("Training Curve Analysis")
    rewards = training['episode_rewards']
    ma = moving_average(rewards, window=20)

    print(f"  Total episodes: {len(rewards)}")
    print(f"  Initial avg reward (ep 1-20):  {np.mean(rewards[:20]):.3f}")
    print(f"  Final avg reward (last 20 ep): {np.mean(rewards[-20:]):.3f}")
    print(f"  Peak episode reward:           {max(rewards):.3f}")
    print(f"  Best reward (checkpoint):      {results['best_reward']:.3f}")

    improvement = (np.mean(rewards[-20:]) - np.mean(rewards[:20]))
    print(f"  Reward improvement:            {improvement:+.3f}")

    # ─── Defect Analysis ─────────────────────────────────────────────────────
    print_section("Defect Leakage Analysis")
    defects = training['episode_defects']
    print(f"  Total defects leaked:          {sum(defects)}")
    print(f"  Avg defects/episode (early):   {np.mean(defects[:20]):.2f}")
    print(f"  Avg defects/episode (late):    {np.mean(defects[-20:]):.2f}")
    defect_reduction = (np.mean(defects[:20]) - np.mean(defects[-20:])) / max(np.mean(defects[:20]), 1e-9) * 100
    print(f"  Defect reduction:              {defect_reduction:.1f}%")

    # ─── Time Savings ─────────────────────────────────────────────────────────
    print_section("Time Savings Analysis")
    time_saved = training['episode_time_saved']
    total_minutes = sum(time_saved) / 60
    print(f"  Total time saved (training):   {total_minutes:.0f} minutes")
    print(f"  Avg time saved/episode:        {np.mean(time_saved):.0f}s")

    # ─── Action Distribution ─────────────────────────────────────────────────
    print_section("Action Distribution (End of Training)")
    counts = training['action_counts']
    total_actions = sum(counts)
    for i, name in enumerate(['Skip Testing', 'Partial Testing', 'Full Testing']):
        pct = counts[i] / max(total_actions, 1) * 100
        print(f"  {name:20s}: {counts[i]:6d} ({pct:5.1f}%)")

    # ─── Baseline Comparison ─────────────────────────────────────────────────
    print_section("Baseline Policy Comparison")
    print(f"  {'Policy':<22} {'Avg Reward':>12} {'Time Saved':>12} {'Defects/ep':>12}")
    print(f"  {'-'*60}")
    for name, metrics in evaluation.items():
        label = {'rl_agent': 'RL Agent (DQN)',
                 'always_full': 'Always Full',
                 'always_partial': 'Always Partial',
                 'risk_threshold': 'Risk Threshold'}.get(name, name)
        print(f"  {label:<22} {metrics['mean_reward']:>12.3f} "
              f"{metrics['mean_time_saved_sec']:>10.0f}s "
              f"{metrics['mean_defects']:>12.2f}")

    rl_r = evaluation['rl_agent']['mean_reward']
    full_r = evaluation['always_full']['mean_reward']
    print(f"\n  RL vs Always-Full:  {((rl_r - full_r) / abs(full_r) * 100):+.1f}% reward improvement")

    # ─── Loss Analysis ───────────────────────────────────────────────────────
    print_section("Training Loss (TD Error)")
    losses = training['episode_losses']
    losses_nonzero = [l for l in losses if l > 0]
    if losses_nonzero:
        print(f"  Initial avg loss:  {np.mean(losses_nonzero[:10]):.4f}")
        print(f"  Final avg loss:    {np.mean(losses_nonzero[-10:]):.4f}")
        print(f"  Loss reduction:    {((np.mean(losses_nonzero[:10]) - np.mean(losses_nonzero[-10:])) / max(np.mean(losses_nonzero[:10]), 1e-9) * 100):.1f}%")

    # ─── Export summary JSON ─────────────────────────────────────────────────
    summary = {
        "n_episodes": len(rewards),
        "final_avg_reward": float(np.mean(rewards[-20:])),
        "improvement_pct": float(improvement),
        "total_time_saved_min": float(total_minutes),
        "defect_reduction_pct": float(defect_reduction),
        "action_distribution": {
            "skip": counts[0], "partial": counts[1], "full": counts[2]
        },
        "baseline_comparison": evaluation,
    }
    out_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'analysis_summary.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Summary saved → {out_path}")


if __name__ == '__main__':
    run_analysis()
