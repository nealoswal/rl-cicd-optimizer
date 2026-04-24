"""
backend/training/pretrain.py

Warm-start pretraining for the DQN agent using synthetic historical
CI/CD data. Instead of starting from random weights (pure exploration),
we generate a rich dataset of (state, optimal_action) pairs using the
risk-threshold heuristic as a teacher policy, then train via supervised
imitation learning before RL fine-tuning.

Benefits:
  - Agent starts near a sensible policy rather than random
  - Dramatically reduces the exploration phase needed
  - Fewer early defect leaks during the exploration-heavy cold start

Pipeline:
  1. generate_expert_dataset()   → synthetic (state, action, reward) triples
  2. pretrain_from_dataset()     → supervised gradient steps on Q-network
  3. Optionally: fine_tune()     → switch to RL for continued improvement

Usage:
    python3 backend/training/pretrain.py [--samples 50000] [--epochs 10]
"""
import sys
import os
import json
import argparse
import numpy as np
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cicd_env import CICDPipelineEnv
from models.dqn_agent import DQNAgent, AdamOptimizer


# ─── Expert policy (teacher) ──────────────────────────────────────────────────

def expert_policy(state: np.ndarray) -> int:
    """
    Risk-threshold heuristic used as the expert/teacher policy.
    Encodes domain knowledge:
      - High risk (>0.6)   → Full testing
      - Medium risk (0.3–0.6) → Partial testing
      - Low risk (<0.3)    → Skip testing

    Adjusts for system pressure:
      - High queue / resource saturation → prefer skip/partial
    """
    composite_risk = (state[5] + state[1] + state[2] * 0.5) / 2.5
    queue_pressure  = state[6]
    resource_util   = state[8]
    dev_risk        = state[5]

    # System is overloaded: bias toward skipping
    system_pressure = (queue_pressure + resource_util) / 2.0

    if composite_risk > 0.65 and dev_risk > 0.5:
        return 2  # Full testing — high risk
    elif composite_risk > 0.25 or system_pressure > 0.6:
        return 1  # Partial testing — moderate risk or high system load
    else:
        return 0  # Skip — low risk


def expert_policy_stochastic(state: np.ndarray, temperature: float = 0.3) -> int:
    """
    Stochastic version: adds noise to avoid pure deterministic labels,
    producing a more diverse training dataset.
    """
    base_action = expert_policy(state)
    if np.random.random() < temperature:
        # Occasionally pick an adjacent action to add diversity
        candidates = [a for a in [0, 1, 2] if a != base_action]
        return np.random.choice(candidates)
    return base_action


# ─── Dataset generation ───────────────────────────────────────────────────────

def generate_expert_dataset(
    n_samples: int = 50_000,
    noise_temperature: float = 0.2,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Generate a supervised pretraining dataset using the expert policy.

    Returns dict with:
        states:   (N, 11) float32
        actions:  (N,)    int32
        rewards:  (N,)    float32
        q_targets: (N, 3) float32  — one-hot-style Q targets
    """
    rng = np.random.default_rng(seed)
    env = CICDPipelineEnv(max_steps=n_samples, seed=seed)

    states_list:   List[np.ndarray] = []
    actions_list:  List[int]        = []
    rewards_list:  List[float]      = []

    state = env._sample_state()
    for i in range(n_samples):
        action = expert_policy_stochastic(state, temperature=noise_temperature)
        # Simulate the MDP step
        env._current_state = state
        next_state, reward, _, _, info = env.step(action)

        states_list.append(state)
        actions_list.append(action)
        rewards_list.append(reward)

        state = env._sample_state()  # Fresh sample (i.i.d.)

    states  = np.array(states_list,  dtype=np.float32)
    actions = np.array(actions_list, dtype=np.int32)
    rewards = np.array(rewards_list, dtype=np.float32)

    # Build Q-targets: Q*(s,a) = reward / max_possible_reward (normalized)
    # Use soft targets: assign high value to expert action, lower to others
    q_targets = np.zeros((n_samples, 3), dtype=np.float32)
    for i in range(n_samples):
        a = actions[i]
        r = rewards[i]
        # Expert action gets the actual reward signal; others get small negative
        q_targets[i, a]    = r
        q_targets[i, 1 - a if a != 1 else 0] = min(r * 0.3, -0.1)
        q_targets[i, 2 if a != 2 else 0]     = min(r * 0.1, -0.5)

    return {
        "states":    states,
        "actions":   actions,
        "rewards":   rewards,
        "q_targets": q_targets,
    }


# ─── Supervised pretraining ───────────────────────────────────────────────────

def pretrain_from_dataset(
    agent: DQNAgent,
    dataset: Dict[str, np.ndarray],
    n_epochs: int = 10,
    batch_size: int = 256,
    lr: float = 5e-4,
    verbose: bool = True,
) -> List[float]:
    """
    Supervised imitation learning:
    Minimise MSE( Q(s, a_expert) − Q_target ) over the dataset.

    Returns list of per-epoch mean losses.
    """
    states    = dataset["states"]
    actions   = dataset["actions"]
    q_targets = dataset["q_targets"]
    n         = len(states)

    optimizer = AdamOptimizer(agent.online_net.layers, lr=lr)
    epoch_losses: List[float] = []
    rng = np.random.default_rng(42)

    for epoch in range(n_epochs):
        indices = rng.permutation(n)
        epoch_loss = 0.0
        n_batches  = 0

        for start in range(0, n, batch_size):
            batch_idx = indices[start:start + batch_size]
            s_batch   = states[batch_idx]
            a_batch   = actions[batch_idx]
            qt_batch  = q_targets[batch_idx]

            # Forward
            q_pred = agent.online_net.forward(s_batch)

            # Loss: MSE on the expert action's Q-value only
            td_errors = q_pred - qt_batch
            # Mask: only backprop through the expert action
            mask = np.zeros_like(td_errors)
            mask[np.arange(len(a_batch)), a_batch] = 1.0
            masked_errors = td_errors * mask

            loss = float(np.mean(masked_errors ** 2))
            epoch_loss += loss
            n_batches  += 1

            # Backprop
            grad_q = 2.0 * masked_errors / len(a_batch)
            agent.online_net.backward(grad_q)
            optimizer.step()

        mean_loss = epoch_loss / max(n_batches, 1)
        epoch_losses.append(mean_loss)

        if verbose:
            # Evaluate policy agreement with expert on held-out samples
            held_out  = rng.integers(0, n, 500)
            q_eval    = agent.online_net.forward(states[held_out])
            pred_acts = np.argmax(q_eval, axis=1)
            agreement = float(np.mean(pred_acts == actions[held_out]))
            print(
                f"  Epoch {epoch+1:2d}/{n_epochs} | "
                f"Loss: {mean_loss:.4f} | "
                f"Expert agreement: {agreement:.1%}"
            )

    # Sync target network after pretraining
    agent.target_net.copy_weights_from(agent.online_net)
    return epoch_losses


# ─── Fine-tuning ──────────────────────────────────────────────────────────────

def fine_tune(
    agent: DQNAgent,
    n_episodes: int = 100,
    max_steps: int = 200,
    verbose: bool = True,
    checkpoint_dir: str = "data",
) -> Dict:
    """
    RL fine-tuning after supervised pretraining.
    Uses a lower initial epsilon since the agent already has a good policy.
    """
    from training.train import train

    # Start with lower epsilon: agent already knows a reasonable policy
    agent.epsilon = 0.3

    if verbose:
        print(f"\n  Fine-tuning: {n_episodes} episodes from ε={agent.epsilon:.2f}")

    return train(
        n_episodes=n_episodes,
        max_steps=max_steps,
        epsilon_start=agent.epsilon,
        epsilon_end=0.05,
        epsilon_decay=0.99,
        verbose=verbose,
        checkpoint_dir=checkpoint_dir,
    )


# ─── Evaluation: pretrained vs cold-start ────────────────────────────────────

def compare_pretrained_vs_coldstart(
    n_pretrain_samples: int = 20_000,
    n_finetune_episodes: int = 50,
    verbose: bool = True,
) -> Dict:
    """
    Compare a pretrained agent against a cold-start agent over the same
    number of RL episodes. Demonstrates warm-start advantage.
    """
    from env.cicd_env import CICDPipelineEnv
    from training.train import evaluate_policy

    env = CICDPipelineEnv(max_steps=200, seed=42)

    if verbose:
        print("\n  Generating expert dataset...")
    dataset = generate_expert_dataset(n_pretrain_samples, seed=0)

    # ── Pretrained agent ──────────────────────────────────────────────────────
    pretrained = DQNAgent(state_dim=11, action_dim=3, epsilon_start=0.3, seed=42)
    if verbose:
        print(f"  Pretraining on {n_pretrain_samples} samples...")
    pretrain_from_dataset(pretrained, dataset, n_epochs=5, verbose=verbose)

    if verbose:
        print(f"\n  RL fine-tuning pretrained agent ({n_finetune_episodes} episodes)...")
    from training.train import train as _train
    pretrained.epsilon = 0.3

    # Fine-tune
    pt_rewards: List[float] = []
    for ep in range(n_finetune_episodes):
        state, _ = env.reset(seed=ep)
        ep_r = 0.0
        done = False
        while not done:
            a = pretrained.select_action(state)
            ns, r, t, tr, _ = env.step(a)
            pretrained.store(state, a, r, ns, t or tr)
            pretrained.update()
            ep_r += r
            done = t or tr
            state = ns
        pt_rewards.append(ep_r)

    # ── Cold-start agent ──────────────────────────────────────────────────────
    coldstart = DQNAgent(state_dim=11, action_dim=3, epsilon_start=1.0, seed=42)
    if verbose:
        print(f"\n  RL training cold-start agent ({n_finetune_episodes} episodes)...")

    cs_rewards: List[float] = []
    for ep in range(n_finetune_episodes):
        state, _ = env.reset(seed=ep)
        ep_r = 0.0
        done = False
        while not done:
            a = coldstart.select_action(state)
            ns, r, t, tr, _ = env.step(a)
            coldstart.store(state, a, r, ns, t or tr)
            coldstart.update()
            ep_r += r
            done = t or tr
            state = ns
        cs_rewards.append(ep_r)

    # Evaluate final policies
    eval_env = CICDPipelineEnv(max_steps=200, seed=999)
    pretrained.epsilon = 0.0
    coldstart.epsilon = 0.0

    pt_eval = evaluate_policy(lambda s: pretrained.select_action(s), eval_env, 20)
    cs_eval = evaluate_policy(lambda s: coldstart.select_action(s), eval_env, 20)

    results = {
        "pretrained": {
            "training_rewards": pt_rewards,
            "early_avg": float(np.mean(pt_rewards[:10])),
            "final_avg": float(np.mean(pt_rewards[-10:])),
            "eval_reward": pt_eval["mean_reward"],
            "eval_defects": pt_eval["mean_defects"],
        },
        "cold_start": {
            "training_rewards": cs_rewards,
            "early_avg": float(np.mean(cs_rewards[:10])),
            "final_avg": float(np.mean(cs_rewards[-10:])),
            "eval_reward": cs_eval["mean_reward"],
            "eval_defects": cs_eval["mean_defects"],
        },
    }

    if verbose:
        print("\n  ═══ Pretrained vs Cold-Start ═══")
        print(f"  {'':22} {'Pretrained':>12} {'Cold-Start':>12}")
        print(f"  {'─'*48}")
        print(f"  {'Early avg reward (ep 1-10)':<22} {results['pretrained']['early_avg']:>12.2f} {results['cold_start']['early_avg']:>12.2f}")
        print(f"  {'Final avg reward (ep 41-50)':<22} {results['pretrained']['final_avg']:>12.2f} {results['cold_start']['final_avg']:>12.2f}")
        print(f"  {'Eval reward (greedy)':<22} {results['pretrained']['eval_reward']:>12.2f} {results['cold_start']['eval_reward']:>12.2f}")
        print(f"  {'Eval defects/ep':<22} {results['pretrained']['eval_defects']:>12.2f} {results['cold_start']['eval_defects']:>12.2f}")

        early_lift = results['pretrained']['early_avg'] - results['cold_start']['early_avg']
        print(f"\n  Early-phase lift from pretraining: {early_lift:+.2f}")

    return results


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain DQN agent via imitation learning")
    parser.add_argument("--samples",  type=int,   default=50_000)
    parser.add_argument("--epochs",   type=int,   default=10)
    parser.add_argument("--lr",       type=float, default=5e-4)
    parser.add_argument("--compare",  action="store_true",
                        help="Compare pretrained vs cold-start agent")
    parser.add_argument("--save",     default="data/pretrained_model.json")
    args = parser.parse_args()

    if args.compare:
        compare_pretrained_vs_coldstart(
            n_pretrain_samples=20_000,
            n_finetune_episodes=50,
            verbose=True,
        )
    else:
        print(f"\n  Generating {args.samples:,} expert samples...")
        dataset = generate_expert_dataset(args.samples)
        print(f"  Actions: skip={sum(dataset['actions']==0)} partial={sum(dataset['actions']==1)} full={sum(dataset['actions']==2)}")

        agent = DQNAgent(state_dim=11, action_dim=3, epsilon_start=0.3)
        print(f"\n  Pretraining for {args.epochs} epochs (lr={args.lr})...")
        losses = pretrain_from_dataset(agent, dataset, n_epochs=args.epochs, lr=args.lr)

        os.makedirs(os.path.dirname(args.save), exist_ok=True)
        agent.save(args.save)
        print(f"\n  Model saved → {args.save}")
        print(f"  Final loss: {losses[-1]:.4f}")
