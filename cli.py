#!/usr/bin/env python3
"""
cli.py — Command-line interface for RL CI/CD Optimizer model management.

Commands:
    train       Run a training session with configurable hyperparameters
    evaluate    Evaluate a saved model and print full report
    compare     Compare multiple saved models
    sweep       Run hyperparameter grid search
    infer       Make a single-commit decision from command-line state input
    experiments List/compare tracked experiments
    serve       Start the FastAPI backend server

Usage:
    python3 cli.py train --episodes 300 --lr 0.001
    python3 cli.py evaluate --model data/best_model.json --episodes 50
    python3 cli.py compare data/best_model.json data/final_model.json
    python3 cli.py sweep --quick
    python3 cli.py infer --risk 0.75 --complexity 0.8 --lines 0.4
    python3 cli.py experiments --list
    python3 cli.py serve --host 0.0.0.0 --port 8000
"""
import sys
import os
import json
import argparse
import time

# Ensure backend is on path regardless of where CLI is invoked from
_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_root, "backend"))

import numpy as np


def _banner():
    print("""
╔═══════════════════════════════════════════════════════╗
║         RL CI/CD OPTIMIZER  —  v1.0                  ║
║   Deep Q-Network Pipeline Scheduling (MDP)           ║
╚═══════════════════════════════════════════════════════╝
""")


# ─── train ────────────────────────────────────────────────────────────────────

def cmd_train(args):
    _banner()
    from training.train import train
    from models.experiment_tracker import ExperimentTracker

    config = {
        "n_episodes":         args.episodes,
        "lr":                 args.lr,
        "gamma":              args.gamma,
        "epsilon_decay":      args.epsilon_decay,
        "batch_size":         args.batch_size,
        "target_update_freq": args.target_sync,
        "max_steps":          args.max_steps,
    }

    print(f"  Training config:")
    for k, v in config.items():
        print(f"    {k:<22}: {v}")
    print()

    tracker = ExperimentTracker(os.path.join(_root, "data", "experiments"))
    run_id = tracker.start_run(
        config=config,
        tags=["cli", "dqn"],
        name=args.name or f"cli-run-{int(time.time())}",
    )
    print(f"  Experiment run_id: {run_id}")
    print()

    metric_batch = []

    def progress_cb(episode, n_episodes, step_metrics):
        metric_batch.append({
            "episode":    episode,
            "reward":     step_metrics["reward"],
            "epsilon":    step_metrics["epsilon"],
            "loss":       step_metrics.get("loss", 0),
            "defects":    step_metrics.get("defects", 0),
            "time_saved": step_metrics.get("time_saved", 0),
        })
        if len(metric_batch) >= 20:
            tracker.log_metrics_batch(run_id, metric_batch.copy())
            metric_batch.clear()

    try:
        results = train(
            n_episodes=args.episodes,
            max_steps=args.max_steps,
            lr=args.lr,
            gamma=args.gamma,
            epsilon_decay=args.epsilon_decay,
            batch_size=args.batch_size,
            target_update_freq=args.target_sync,
            checkpoint_dir=os.path.join(_root, "data"),
            verbose=True,
            progress_callback=progress_cb,
        )
        if metric_batch:
            tracker.log_metrics_batch(run_id, metric_batch)

        tracker.end_run(
            run_id,
            final_reward=results["best_reward"],
            model_path=os.path.join(_root, "data", "best_model.json"),
            summary={
                "action_counts":      results["training"]["action_counts"],
                "rl_eval_reward":     results["evaluation"]["rl_agent"]["mean_reward"],
                "rl_vs_full_pct":     round(
                    (results["evaluation"]["rl_agent"]["mean_reward"] -
                     results["evaluation"]["always_full"]["mean_reward"]) /
                    abs(results["evaluation"]["always_full"]["mean_reward"]) * 100, 1
                ),
            },
        )
        print(f"\n  Experiment {run_id} saved. Best reward: {results['best_reward']:.3f}")
        tracker.print_leaderboard(top_n=5)

    except Exception as e:
        tracker.fail_run(run_id, str(e))
        raise


# ─── evaluate ─────────────────────────────────────────────────────────────────

def cmd_evaluate(args):
    _banner()
    from training.evaluate import generate_report

    if not os.path.exists(args.model):
        print(f"  ERROR: Model not found: {args.model}")
        sys.exit(1)

    report = generate_report(
        model_path=args.model,
        n_episodes=args.episodes,
        output_path=args.output,
        verbose=True,
    )

    if args.json:
        print("\n" + json.dumps(report["summary"], indent=2))


# ─── compare ──────────────────────────────────────────────────────────────────

def cmd_compare(args):
    _banner()
    from training.evaluate import generate_report
    from env.cicd_env import CICDPipelineEnv
    from models.dqn_agent import DQNAgent
    from training.train import evaluate_policy

    print(f"  Comparing {len(args.models)} models over {args.episodes} episodes each\n")

    results = []
    env = CICDPipelineEnv(max_steps=200, seed=42)

    for model_path in args.models:
        if not os.path.exists(model_path):
            print(f"  SKIP: {model_path} not found")
            continue
        agent = DQNAgent(state_dim=11, action_dim=3, epsilon_start=0.0)
        agent.load(model_path)
        agent.epsilon = 0.0
        r = evaluate_policy(lambda s: agent.select_action(s), env, n_episodes=args.episodes)
        results.append((model_path, r))
        print(f"  {os.path.basename(model_path):<30}: reward={r['mean_reward']:7.2f} ± {r['std_reward']:.2f}  "
              f"defects={r['mean_defects']:.1f}  time_saved={r['mean_time_saved_sec']:.0f}s")

    if results:
        best = max(results, key=lambda x: x[1]["mean_reward"])
        print(f"\n  Best model: {os.path.basename(best[0])} (reward={best[1]['mean_reward']:.2f})")


# ─── sweep ────────────────────────────────────────────────────────────────────

def cmd_sweep(args):
    _banner()
    sys.path.insert(0, os.path.join(_root, "notebooks"))
    from hyperparameter_sweep import run_sweep, analyze_sweep, print_analysis

    print(f"  Running hyperparameter sweep (quick={args.quick})\n")
    results = run_sweep(quick=args.quick)
    analysis = analyze_sweep(results)
    print_analysis(analysis)

    out = os.path.join(_root, "data", "sweep_results.json")
    slim = [{**r, "seed_rewards": [round(x, 3) for x in r["seed_rewards"]]} for r in results]
    with open(out, "w") as f:
        json.dump({"results": slim, "best_config": analysis["best"]["config"]}, f, indent=2)
    print(f"\n  Sweep results → {out}")


# ─── infer ────────────────────────────────────────────────────────────────────

def cmd_infer(args):
    _banner()
    from models.dqn_agent import DQNAgent

    model_path = args.model or os.path.join(_root, "data", "best_model.json")
    if not os.path.exists(model_path):
        print(f"  ERROR: No model at {model_path}. Run: python3 cli.py train")
        sys.exit(1)

    agent = DQNAgent(state_dim=11, action_dim=3, epsilon_start=0.0)
    agent.load(model_path)
    agent.epsilon = 0.0

    state = np.array([
        args.lines,
        args.complexity,
        args.file_risk,
        args.dev_success,
        args.dev_freq,
        args.risk,
        args.queue,
        args.latency,
        args.resource,
        args.time_since_fail,
        args.hour / 24.0,
    ], dtype=np.float32)

    q_values = agent.get_q_values(state)
    action   = int(np.argmax(q_values))
    exp_q    = np.exp(q_values - q_values.max())
    softmax  = exp_q / exp_q.sum()

    NAMES    = ["Skip Testing", "Partial Testing", "Full Testing"]
    TIMES    = ["~10s", "~3min", "~10min"]
    composite_risk = (state[5] + state[1]) / 2.0

    print("  Input state:")
    labels = ["lines_changed","file_complexity","file_type_risk","dev_success_rate",
              "dev_commit_freq","dev_risk_score","queue_length","pipeline_latency",
              "resource_util","time_since_fail","hour_of_day"]
    for l, v in zip(labels, state):
        bar = "█" * int(v * 20) + "░" * (20 - int(v * 20))
        print(f"    {l:<22} {bar} {v:.3f}")

    print(f"\n  Composite risk: {composite_risk:.3f} ({'HIGH' if composite_risk > 0.5 else 'LOW'})")
    print(f"\n  Q-values:")
    for i, (name, q, sm) in enumerate(zip(NAMES, q_values, softmax)):
        marker = " ◄ SELECTED" if i == action else ""
        print(f"    [{i}] {name:<20} Q={q:+.4f}  confidence={sm*100:.1f}%{marker}")

    print(f"\n  Decision: {NAMES[action]} ({TIMES[action]})")
    print(f"  Confidence: {softmax[action]*100:.1f}%")


# ─── experiments ──────────────────────────────────────────────────────────────

def cmd_experiments(args):
    _banner()
    from models.experiment_tracker import ExperimentTracker

    tracker = ExperimentTracker(os.path.join(_root, "data", "experiments"))

    if args.list:
        runs = tracker.list_runs()
        if not runs:
            print("  No experiments recorded yet. Run: python3 cli.py train")
            return
        print(f"  {'Run ID':<10} {'Name':<24} {'Status':<12} {'Started':<26} {'Reward':>8}")
        print(f"  {'─'*82}")
        for r in runs:
            print(f"  {r['run_id']:<10} {r['name']:<24} {r['status']:<12} "
                  f"{r['started_at'][:19]:<26} {str(r.get('final_reward', '—')):>8}")

    elif args.leaderboard:
        tracker.print_leaderboard(top_n=args.top)

    elif args.export:
        tracker.export_csv(args.export, args.output or f"data/{args.export}_metrics.csv")


# ─── serve ────────────────────────────────────────────────────────────────────

def cmd_serve(args):
    _banner()
    try:
        import uvicorn
        print(f"  Starting FastAPI server on {args.host}:{args.port}")
        print(f"  Docs: http://{args.host}:{args.port}/docs\n")
        sys.path.insert(0, os.path.join(_root, "backend"))
        uvicorn.run(
            "api.server:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            log_level="info",
        )
    except ImportError:
        print("  ERROR: uvicorn not installed. Run: pip install uvicorn fastapi")
        sys.exit(1)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="rl-cicd",
        description="RL CI/CD Optimizer — model management CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Train the DQN agent")
    p_train.add_argument("--episodes",     type=int,   default=300)
    p_train.add_argument("--lr",           type=float, default=1e-3)
    p_train.add_argument("--gamma",        type=float, default=0.99)
    p_train.add_argument("--epsilon-decay",type=float, default=0.995, dest="epsilon_decay")
    p_train.add_argument("--batch-size",   type=int,   default=64,    dest="batch_size")
    p_train.add_argument("--target-sync",  type=int,   default=100,   dest="target_sync")
    p_train.add_argument("--max-steps",    type=int,   default=200,   dest="max_steps")
    p_train.add_argument("--name",         type=str,   default=None)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate a saved model")
    p_eval.add_argument("--model",    default="data/best_model.json")
    p_eval.add_argument("--episodes", type=int, default=50)
    p_eval.add_argument("--output",   default="data/evaluation_report.json")
    p_eval.add_argument("--json",     action="store_true", help="Print JSON summary")

    # compare
    p_cmp = sub.add_parser("compare", help="Compare multiple model files")
    p_cmp.add_argument("models", nargs="+", help="Paths to model JSON files")
    p_cmp.add_argument("--episodes", type=int, default=30)

    # sweep
    p_sw = sub.add_parser("sweep", help="Hyperparameter grid search")
    p_sw.add_argument("--quick", action="store_true", help="Small sweep for testing")

    # infer
    p_inf = sub.add_parser("infer", help="Make one decision from CLI state")
    p_inf.add_argument("--model",          default=None)
    p_inf.add_argument("--lines",          type=float, default=0.3)
    p_inf.add_argument("--complexity",     type=float, default=0.4)
    p_inf.add_argument("--file-risk",      type=float, default=0.3,  dest="file_risk")
    p_inf.add_argument("--dev-success",    type=float, default=0.85, dest="dev_success")
    p_inf.add_argument("--dev-freq",       type=float, default=0.5,  dest="dev_freq")
    p_inf.add_argument("--risk",           type=float, default=0.4)
    p_inf.add_argument("--queue",          type=float, default=0.2)
    p_inf.add_argument("--latency",        type=float, default=0.2)
    p_inf.add_argument("--resource",       type=float, default=0.5)
    p_inf.add_argument("--time-since-fail",type=float, default=0.7,  dest="time_since_fail")
    p_inf.add_argument("--hour",           type=float, default=14.0)

    # experiments
    p_exp = sub.add_parser("experiments", help="Manage experiment runs")
    p_exp.add_argument("--list",       action="store_true")
    p_exp.add_argument("--leaderboard",action="store_true")
    p_exp.add_argument("--top",        type=int, default=10)
    p_exp.add_argument("--export",     type=str, default=None, help="Export run_id metrics to CSV")
    p_exp.add_argument("--output",     type=str, default=None)

    # serve
    p_srv = sub.add_parser("serve", help="Start the FastAPI backend")
    p_srv.add_argument("--host",   default="0.0.0.0")
    p_srv.add_argument("--port",   type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")

    args = parser.parse_args()

    dispatch = {
        "train":       cmd_train,
        "evaluate":    cmd_evaluate,
        "compare":     cmd_compare,
        "sweep":       cmd_sweep,
        "infer":       cmd_infer,
        "experiments": cmd_experiments,
        "serve":       cmd_serve,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
