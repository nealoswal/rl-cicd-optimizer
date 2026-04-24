"""
Training loop for DQN agent on CI/CD pipeline environment.
Includes: episode tracking, comparison vs static baselines, model checkpointing.
"""
import sys
import os
import json
import numpy as np
from typing import Dict, List, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.cicd_env import CICDPipelineEnv
from models.dqn_agent import DQNAgent


# ---------------------------------------------------------------------------
# Static baseline policies for comparison
# ---------------------------------------------------------------------------

def always_full_policy(_state: np.ndarray) -> int:
    return 2

def always_partial_policy(_state: np.ndarray) -> int:
    return 1

def risk_threshold_policy(state: np.ndarray, threshold: float = 0.5) -> int:
    composite_risk = (state[5] + state[1]) / 2.0
    if composite_risk > threshold:
        return 2
    elif composite_risk > threshold * 0.5:
        return 1
    return 0


def evaluate_policy(policy_fn, env: CICDPipelineEnv, n_episodes: int = 20,
                    seed: int = 999) -> Dict[str, float]:
    """Run a policy for n_episodes and return average metrics."""
    rewards, time_saved, defects = [], [], []
    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed + ep)
        ep_reward = 0.0
        ep_time = 0.0
        ep_defects = 0
        done = False
        while not done:
            action = policy_fn(state)
            state, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_time += info["time_saved_sec"]
            ep_defects += int(info["defect_leaked"])
            done = terminated or truncated
        rewards.append(ep_reward)
        time_saved.append(ep_time)
        defects.append(ep_defects)

    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_time_saved_sec": float(np.mean(time_saved)),
        "mean_defects": float(np.mean(defects)),
    }


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------

def train(
    n_episodes: int = 300,
    max_steps: int = 200,
    lr: float = 1e-3,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay: float = 0.995,
    batch_size: int = 64,
    buffer_size: int = 10_000,
    target_update_freq: int = 100,
    checkpoint_dir: str = "data",
    verbose: bool = True,
    progress_callback=None,
) -> Dict[str, Any]:

    os.makedirs(checkpoint_dir, exist_ok=True)

    env = CICDPipelineEnv(max_steps=max_steps, seed=42)
    agent = DQNAgent(
        state_dim=11, action_dim=3,
        lr=lr, gamma=gamma,
        epsilon_start=epsilon_start, epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        batch_size=batch_size, buffer_size=buffer_size,
        target_update_freq=target_update_freq,
        seed=42,
    )

    episode_rewards: List[float] = []
    episode_defects: List[int] = []
    episode_time_saved: List[float] = []
    episode_losses: List[float] = []
    episode_epsilons: List[float] = []
    action_counts = [0, 0, 0]

    best_reward = -np.inf

    for episode in range(n_episodes):
        state, _ = env.reset(seed=episode)
        ep_reward = 0.0
        ep_defects = 0
        ep_time = 0.0
        ep_loss = []

        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            agent.store(state, action, reward, next_state, done)
            loss = agent.update()
            if loss is not None:
                ep_loss.append(loss)

            ep_reward += reward
            ep_defects += int(info["defect_leaked"])
            ep_time += info["time_saved_sec"]
            action_counts[action] += 1
            state = next_state

        episode_rewards.append(ep_reward)
        episode_defects.append(ep_defects)
        episode_time_saved.append(ep_time)
        episode_losses.append(float(np.mean(ep_loss)) if ep_loss else 0.0)
        episode_epsilons.append(agent.epsilon)

        # Checkpoint best model
        if ep_reward > best_reward:
            best_reward = ep_reward
            agent.save(os.path.join(checkpoint_dir, "best_model.json"))

        if verbose and (episode + 1) % 50 == 0:
            avg_r = np.mean(episode_rewards[-50:])
            avg_d = np.mean(episode_defects[-50:])
            avg_t = np.mean(episode_time_saved[-50:])
            print(
                f"Ep {episode+1:4d}/{n_episodes} | "
                f"Avg Reward: {avg_r:6.2f} | "
                f"Avg Defects: {avg_d:.2f} | "
                f"Time Saved: {avg_t:.0f}s | "
                f"ε: {agent.epsilon:.3f}"
            )

        if progress_callback:
            progress_callback(episode + 1, n_episodes, {
                "reward": ep_reward,
                "defects": ep_defects,
                "time_saved": ep_time,
                "epsilon": agent.epsilon,
                "loss": episode_losses[-1],
            })

    # Save final model
    agent.save(os.path.join(checkpoint_dir, "final_model.json"))

    # Baseline comparison
    eval_env = CICDPipelineEnv(max_steps=max_steps, seed=777)
    rl_eval = evaluate_policy(
        lambda s: agent.select_action(s), eval_env, n_episodes=30
    )
    baseline_full = evaluate_policy(always_full_policy, eval_env, n_episodes=30)
    baseline_partial = evaluate_policy(always_partial_policy, eval_env, n_episodes=30)
    baseline_threshold = evaluate_policy(risk_threshold_policy, eval_env, n_episodes=30)

    results = {
        "training": {
            "episode_rewards": episode_rewards,
            "episode_defects": episode_defects,
            "episode_time_saved": episode_time_saved,
            "episode_losses": episode_losses,
            "episode_epsilons": episode_epsilons,
            "action_counts": action_counts,
            "n_episodes": n_episodes,
        },
        "evaluation": {
            "rl_agent": rl_eval,
            "always_full": baseline_full,
            "always_partial": baseline_partial,
            "risk_threshold": baseline_threshold,
        },
        "best_reward": best_reward,
    }

    with open(os.path.join(checkpoint_dir, "training_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    if verbose:
        print("\n=== Baseline Comparison ===")
        for name, metrics in results["evaluation"].items():
            print(
                f"  {name:20s}: reward={metrics['mean_reward']:6.2f} | "
                f"defects={metrics['mean_defects']:.2f} | "
                f"time_saved={metrics['mean_time_saved_sec']:.0f}s"
            )

    return results


if __name__ == "__main__":
    train(n_episodes=300, verbose=True)
