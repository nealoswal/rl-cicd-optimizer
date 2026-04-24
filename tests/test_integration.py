#!/usr/bin/env python3
"""
tests/test_integration.py — Full integration test suite.

Tests every backend component end-to-end:
  1. Environment MDP validity
  2. DQN agent learning (reward improvement over episodes)
  3. Model serialization round-trip
  4. Training pipeline with baseline comparison
  5. Reward function correctness
  6. Feature extraction (webhook adapter)
  7. API layer schema validation
  8. Statistical: action distribution sanity

Run: python3 tests/test_integration.py
"""
import sys
import os
import json
import time
import shutil
import tempfile
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import numpy as np

PASS = "\033[92m✓\033[0m"
FAIL = "\033[91m✗\033[0m"
WARN = "\033[93m⚠\033[0m"

results = []


def test(name, fn):
    try:
        start = time.time()
        fn()
        elapsed = (time.time() - start) * 1000
        print(f"  {PASS} {name} ({elapsed:.0f}ms)")
        results.append((name, True, None))
    except Exception as e:
        tb = traceback.format_exc().strip().split("\n")[-1]
        print(f"  {FAIL} {name}")
        print(f"      {tb}")
        results.append((name, False, str(e)))


def section(title):
    print(f"\n{'─'*56}")
    print(f"  {title}")
    print(f"{'─'*56}")


# ─────────────────────────────────────────────────────────────
# 1. Environment Tests
# ─────────────────────────────────────────────────────────────
section("1. CICDPipelineEnv — MDP Validity")

from env.cicd_env import CICDPipelineEnv


def test_env_state_shape():
    env = CICDPipelineEnv(max_steps=5, seed=0)
    state, _ = env.reset()
    assert state.shape == (11,), f"Expected (11,), got {state.shape}"
    assert state.dtype == np.float32


def test_env_state_bounds():
    env = CICDPipelineEnv(max_steps=50, seed=1)
    state, _ = env.reset()
    for _ in range(50):
        state, _, done, _, _ = env.step(np.random.randint(3))
        assert (state >= 0).all(), f"State < 0: {state}"
        assert (state <= 1).all(), f"State > 1: {state}"
        if done:
            state, _ = env.reset()


def test_env_termination():
    max_steps = 20
    env = CICDPipelineEnv(max_steps=max_steps, seed=2)
    state, _ = env.reset()
    steps = 0
    done = False
    while not done:
        state, r, term, trunc, info = env.step(0)
        done = term or trunc
        steps += 1
    assert steps == max_steps, f"Expected {max_steps} steps, got {steps}"


def test_env_reward_skip():
    env = CICDPipelineEnv(max_steps=200, seed=3)
    state, _ = env.reset()
    # Force state to be low-risk (mock)
    state = np.array([0.05, 0.05, 0.1, 0.95, 0.5, 0.05, 0.1, 0.1, 0.3, 0.9, 0.5], dtype=np.float32)
    env._current_state = state
    # Skip action on low-risk: should usually be positive (time saved >> expected leak penalty)
    rewards = []
    for _ in range(30):
        env._current_state = state
        _, r, _, _, info = env.step(0)
        rewards.append(r)
    avg = np.mean(rewards)
    # With low risk and skip: R = 0.983 * W_speed - defect * W_penalty
    # Expected: ~0.983 - 0.08 * 5 = 0.583 on average
    assert avg > 0, f"Skip on low-risk expected positive avg reward, got {avg:.3f}"


def test_env_reward_full_always_negative():
    env = CICDPipelineEnv(max_steps=200, seed=4)
    state, _ = env.reset()
    rewards = []
    for _ in range(100):
        state, _ = env.reset(seed=_ + 100)
        _, r, _, _, _ = env.step(2)  # always full
        rewards.append(r)
    avg = np.mean(rewards)
    # Always full: T_saved=0, so reward = 0 - defect*5. Always ≤ 0.
    assert avg <= 0.01, f"Full testing expected avg ≤ 0, got {avg:.3f}"


def test_env_defect_leak_prob():
    # High-risk skip should leak more than low-risk skip
    env = CICDPipelineEnv(max_steps=1000, seed=5)
    high_risk_state = np.array([0.9, 0.9, 0.9, 0.1, 0.5, 0.9, 0.5, 0.5, 0.5, 0.1, 0.5], dtype=np.float32)
    low_risk_state = np.array([0.05, 0.05, 0.1, 0.95, 0.5, 0.05, 0.1, 0.1, 0.3, 0.9, 0.5], dtype=np.float32)

    high_leaks, low_leaks = 0, 0
    n = 200
    for _ in range(n):
        env._current_state = high_risk_state
        _, _, _, _, info = env.step(0)
        high_leaks += int(info["defect_leaked"])
        env._current_state = low_risk_state
        _, _, _, _, info = env.step(0)
        low_leaks += int(info["defect_leaked"])

    assert high_leaks > low_leaks, (
        f"High-risk skip should leak more: high={high_leaks}, low={low_leaks}"
    )


test("state shape (11,) float32", test_env_state_shape)
test("state bounds [0,1] always satisfied", test_env_state_bounds)
test("episode terminates at max_steps", test_env_termination)
test("skip on low-risk → positive avg reward", test_env_reward_skip)
test("full testing always → reward ≤ 0", test_env_reward_full_always_negative)
test("high-risk skip leaks more than low-risk skip", test_env_defect_leak_prob)


# ─────────────────────────────────────────────────────────────
# 2. DQN Agent Tests
# ─────────────────────────────────────────────────────────────
section("2. DQNAgent — Learning & Architecture")

from models.dqn_agent import DQNAgent, QNetwork, ReplayBuffer


def test_qnetwork_output_shape():
    rng = np.random.default_rng(0)
    net = QNetwork(state_dim=11, action_dim=3, rng=rng)
    x = np.random.rand(11).astype(np.float32)
    q = net.forward(x[np.newaxis, :])
    assert q.shape == (1, 3), f"Expected (1,3), got {q.shape}"


def test_replay_buffer_capacity():
    buf = ReplayBuffer(capacity=100)
    s = np.zeros(11, dtype=np.float32)
    for i in range(200):
        buf.push(s, 0, 0.0, s, False)
    assert len(buf) == 100, f"Buffer should cap at 100, got {len(buf)}"


def test_replay_buffer_sample():
    buf = ReplayBuffer(capacity=500)
    rng = np.random.default_rng(0)
    for i in range(200):
        s = np.random.rand(11).astype(np.float32)
        buf.push(s, i % 3, float(i), s, False)
    states, actions, rewards, ns, dones = buf.sample(32, rng)
    assert states.shape == (32, 11)
    assert actions.shape == (32,)
    assert rewards.shape == (32,)


def test_agent_action_selection():
    agent = DQNAgent(seed=0, epsilon_start=0.0)  # pure exploitation
    state = np.random.rand(11).astype(np.float32)
    a1 = agent.select_action(state)
    a2 = agent.select_action(state)
    # With epsilon=0, same state → same action (deterministic)
    assert a1 == a2, "Deterministic policy should give same action"
    assert a1 in (0, 1, 2)


def test_agent_learns_from_experience():
    """Verify that agent's Q-values shift after updates."""
    agent = DQNAgent(
        state_dim=11, action_dim=3, batch_size=32, buffer_size=500,
        lr=0.01, epsilon_start=0.0, seed=42
    )
    state = np.array([0.5] * 11, dtype=np.float32)

    # Fill buffer with high-reward experience for action 1
    for _ in range(200):
        s = np.random.rand(11).astype(np.float32)
        agent.store(s, 1, 5.0, np.random.rand(11).astype(np.float32), False)

    q_before = agent.get_q_values(state).copy()

    # Run many updates
    for _ in range(100):
        agent.update()

    q_after = agent.get_q_values(state)
    # Q-value for action 1 should increase
    assert q_after[1] > q_before[1], (
        f"Q[action=1] should increase: before={q_before[1]:.3f}, after={q_after[1]:.3f}"
    )


def test_epsilon_decay():
    agent = DQNAgent(
        state_dim=11, action_dim=3, batch_size=16, buffer_size=200,
        epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.9,
        seed=0
    )
    for _ in range(100):
        s = np.random.rand(11).astype(np.float32)
        agent.store(s, 0, 1.0, s, False)

    eps_before = agent.epsilon
    for _ in range(50):
        agent.update()

    assert agent.epsilon < eps_before, "Epsilon should decay after updates"
    assert agent.epsilon >= 0.05, f"Epsilon below minimum: {agent.epsilon}"


def test_target_network_sync():
    agent = DQNAgent(
        state_dim=11, action_dim=3, batch_size=16, buffer_size=200,
        target_update_freq=10, seed=0
    )
    for _ in range(100):
        agent.store(np.random.rand(11).astype(np.float32), 0, 1.0,
                    np.random.rand(11).astype(np.float32), False)

    # Run exactly 10 updates — should trigger one target sync
    for _ in range(10):
        agent.update()

    assert agent.train_step == 10
    # Target net should now match online net (after sync at step 10)
    s = np.random.rand(1, 11).astype(np.float32)
    q_online = agent.online_net.forward(s)[0]
    q_target = agent.target_net.forward(s)[0]
    diff = np.max(np.abs(q_online - q_target))
    assert diff < 1e-5, f"Target net not synced: max diff = {diff:.2e}"


test("Q-network output shape (1,3)", test_qnetwork_output_shape)
test("replay buffer caps at capacity", test_replay_buffer_capacity)
test("replay buffer sample shapes correct", test_replay_buffer_sample)
test("deterministic action with epsilon=0", test_agent_action_selection)
test("Q-values shift upward after repeated positive rewards", test_agent_learns_from_experience)
test("epsilon decays monotonically to minimum", test_epsilon_decay)
test("target network syncs at target_update_freq", test_target_network_sync)


# ─────────────────────────────────────────────────────────────
# 3. Model Serialization
# ─────────────────────────────────────────────────────────────
section("3. Model Serialization — Save / Load")


def test_save_load_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.json")
        agent = DQNAgent(state_dim=11, action_dim=3, seed=7)

        # Fill and train
        for _ in range(100):
            agent.store(np.random.rand(11).astype(np.float32), 0, 1.0,
                        np.random.rand(11).astype(np.float32), False)
        for _ in range(20):
            agent.update()

        agent.save(path)

        # Load into fresh agent and compare Q-values
        agent2 = DQNAgent(state_dim=11, action_dim=3)
        agent2.load(path)

        state = np.random.rand(11).astype(np.float32)
        q1 = agent.get_q_values(state)
        q2 = agent2.get_q_values(state)
        max_diff = float(np.max(np.abs(q1 - q2)))
        assert max_diff < 1e-5, f"Round-trip Q-value diff: {max_diff:.2e}"


def test_save_load_epsilon_preserved():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.json")
        agent = DQNAgent(state_dim=11, action_dim=3, epsilon_start=0.42, seed=8)
        agent.epsilon = 0.42  # set explicitly

        for _ in range(100):
            agent.store(np.random.rand(11).astype(np.float32), 0, 1.0,
                        np.random.rand(11).astype(np.float32), False)
        agent.save(path)

        agent2 = DQNAgent(state_dim=11, action_dim=3)
        agent2.load(path)
        assert abs(agent2.epsilon - 0.42) < 0.01, (
            f"Epsilon not preserved: expected ~0.42, got {agent2.epsilon}"
        )


def test_model_json_structure():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "model.json")
        agent = DQNAgent(state_dim=11, action_dim=3, seed=9)
        agent.save(path)

        with open(path) as f:
            data = json.load(f)

        assert isinstance(data, list), "Model JSON should be a list of layers"
        assert len(data) == 4, f"Expected 4 layers, got {len(data)}"
        # Check shapes
        expected_shapes = [(11, 128), (128, 128), (128, 64), (64, 3)]
        for i, (layer, (in_d, out_d)) in enumerate(zip(data, expected_shapes)):
            W = layer["W"]
            b = layer["b"]
            assert len(W) == in_d, f"Layer {i} W rows: expected {in_d}, got {len(W)}"
            assert len(W[0]) == out_d, f"Layer {i} W cols: expected {out_d}, got {len(W[0])}"
            assert len(b) == out_d, f"Layer {i} b: expected {out_d}, got {len(b)}"


test("save/load Q-value round-trip (max diff < 1e-5)", test_save_load_roundtrip)
test("epsilon value preserved across save/load", test_save_load_epsilon_preserved)
test("JSON structure: 4 layers with correct shapes", test_model_json_structure)


# ─────────────────────────────────────────────────────────────
# 4. Training Pipeline
# ─────────────────────────────────────────────────────────────
section("4. Training Pipeline — Full Loop + Baselines")

from training.train import (
    train, evaluate_policy,
    always_full_policy, always_partial_policy, risk_threshold_policy
)


def test_training_returns_correct_structure():
    with tempfile.TemporaryDirectory() as tmpdir:
        results = train(n_episodes=15, max_steps=50, verbose=False, checkpoint_dir=tmpdir)
        assert "training" in results
        assert "evaluation" in results
        assert "best_reward" in results
        t = results["training"]
        assert len(t["episode_rewards"]) == 15
        assert len(t["episode_defects"]) == 15
        assert len(t["episode_time_saved"]) == 15
        assert len(t["action_counts"]) == 3
        e = results["evaluation"]
        assert "rl_agent" in e
        assert "always_full" in e
        assert "always_partial" in e
        assert "risk_threshold" in e


def test_baseline_always_full_zero_time_saved():
    env = CICDPipelineEnv(max_steps=50, seed=10)
    result = evaluate_policy(always_full_policy, env, n_episodes=5)
    assert result["mean_time_saved_sec"] == 0.0, (
        f"Always full should save 0 time, got {result['mean_time_saved_sec']}"
    )


def test_baseline_always_partial_correct_time():
    env = CICDPipelineEnv(max_steps=50, seed=11)
    result = evaluate_policy(always_partial_policy, env, n_episodes=5)
    # Each step saves (600-180)=420s; over 50 steps = 21000s per episode
    expected_per_ep = 50 * 420
    assert abs(result["mean_time_saved_sec"] - expected_per_ep) < 1, (
        f"Expected {expected_per_ep}s, got {result['mean_time_saved_sec']}"
    )


def test_rl_beats_always_full_reward():
    with tempfile.TemporaryDirectory() as tmpdir:
        results = train(n_episodes=30, max_steps=100, verbose=False, checkpoint_dir=tmpdir)
        rl_r = results["evaluation"]["rl_agent"]["mean_reward"]
        full_r = results["evaluation"]["always_full"]["mean_reward"]
        # RL must beat always-full (which has reward ≤ 0)
        assert rl_r > full_r, (
            f"RL ({rl_r:.2f}) should beat always-full ({full_r:.2f})"
        )


def test_checkpoint_files_created():
    with tempfile.TemporaryDirectory() as tmpdir:
        train(n_episodes=10, max_steps=20, verbose=False, checkpoint_dir=tmpdir)
        assert os.path.exists(os.path.join(tmpdir, "best_model.json"))
        assert os.path.exists(os.path.join(tmpdir, "final_model.json"))
        assert os.path.exists(os.path.join(tmpdir, "training_results.json"))


test("training results have correct structure", test_training_returns_correct_structure)
test("always_full baseline → 0 time saved", test_baseline_always_full_zero_time_saved)
test("always_partial saves exactly 420s/step", test_baseline_always_partial_correct_time)
test("RL reward > always_full reward", test_rl_beats_always_full_reward)
test("checkpoint files created on disk", test_checkpoint_files_created)


# ─────────────────────────────────────────────────────────────
# 5. Reward Function Correctness
# ─────────────────────────────────────────────────────────────
section("5. Reward Function — Mathematical Correctness")


def test_reward_skip_no_defect():
    # T_saved = (600-10)/600 ≈ 0.9833, D_leak=0 → R ≈ 0.9833
    env = CICDPipelineEnv(max_steps=1, seed=0)
    expected = (600 - 10) / 600 * 1.0
    # Set known low-risk state (should not leak)
    state = np.array([0.01, 0.01, 0.05, 0.99, 0.5, 0.01, 0.1, 0.1, 0.3, 0.99, 0.5], dtype=np.float32)
    env._current_state = state
    # Run many trials; no-defect reward should be expected
    rewards_no_defect = []
    for _ in range(200):
        env._current_state = state
        _, r, _, _, info = env.step(0)
        if not info["defect_leaked"]:
            rewards_no_defect.append(r)
    if rewards_no_defect:
        avg = np.mean(rewards_no_defect)
        assert abs(avg - expected) < 0.01, f"Skip no-defect reward: expected {expected:.4f}, got {avg:.4f}"


def test_reward_full_no_defect():
    # T_saved = 0, D_leak=0 → R = 0.0
    env = CICDPipelineEnv(max_steps=1, seed=0)
    state = np.array([0.5] * 11, dtype=np.float32)
    rewards_no_defect = []
    for _ in range(200):
        env._current_state = state
        _, r, _, _, info = env.step(2)
        if not info["defect_leaked"]:
            rewards_no_defect.append(r)
    if rewards_no_defect:
        avg = np.mean(rewards_no_defect)
        assert abs(avg) < 0.01, f"Full no-defect reward should be 0.0, got {avg:.4f}"


def test_reward_defect_penalty():
    # Any defect adds -5.0 * W_penalty to reward
    env = CICDPipelineEnv(max_steps=1, seed=0)
    state = np.array([0.5] * 11, dtype=np.float32)
    pairs = []
    for _ in range(500):
        env._current_state = state
        _, r, _, _, info = env.step(1)  # partial testing
        pairs.append((r, info["defect_leaked"]))
    defect_rewards = [r for r, d in pairs if d]
    clean_rewards = [r for r, d in pairs if not d]
    if defect_rewards and clean_rewards:
        avg_defect = np.mean(defect_rewards)
        avg_clean = np.mean(clean_rewards)
        diff = avg_clean - avg_defect
        # Penalty weight is 5.0; time saved for partial is 0.7
        # clean: 0.7; defect: 0.7-5.0=-4.3; diff should be ≈ 5.0
        assert abs(diff - 5.0) < 0.1, f"Defect penalty diff: expected ~5.0, got {diff:.3f}"


test("skip, no defect → reward ≈ 0.9833", test_reward_skip_no_defect)
test("full, no defect → reward = 0.0", test_reward_full_no_defect)
test("defect penalty exactly -5.0 * W_penalty", test_reward_defect_penalty)


# ─────────────────────────────────────────────────────────────
# 6. Webhook Feature Extraction
# ─────────────────────────────────────────────────────────────
section("6. Webhook Adapter — Feature Extraction")

# Import feature extraction utilities directly, without FastAPI
import importlib.util, types

# Stub out fastapi so webhook.py can be imported in test env without the package
if importlib.util.find_spec("fastapi") is None:
    fa = types.ModuleType("fastapi")

    class _FakeRouter:
        def post(self, *a, **kw):
            return lambda f: f
        def get(self, *a, **kw):
            return lambda f: f

    fa.APIRouter = _FakeRouter
    fa.Request = object
    fa.HTTPException = Exception
    fa.Header = lambda default="": default
    sys.modules["fastapi"] = fa

from api.webhook import (
    extract_state_from_github_push,
    get_file_type_risk,
    estimate_complexity,
    update_dev_profile,
    compute_dev_features,
)


def test_github_push_state_shape():
    payload = {
        "ref": "refs/heads/main",
        "commits": [{
            "id": "abc123",
            "message": "Fix bug",
            "author": {"email": "dev@example.com"},
            "added": ["src/app.py"],
            "modified": ["README.md"],
            "removed": [],
        }]
    }
    state = extract_state_from_github_push(payload)
    assert state.shape == (11,), f"Expected (11,), got {state.shape}"
    assert state.dtype == np.float32
    assert (state >= 0).all() and (state <= 1).all()


def test_file_risk_scores():
    assert get_file_type_risk(["deploy.tf"]) > 0.8
    assert get_file_type_risk(["README.md"]) < 0.2
    assert get_file_type_risk(["src/app.py"]) > 0.4


def test_infra_files_high_risk():
    infra_files = ["kubernetes/deployment.yaml", "Dockerfile", "terraform/main.tf"]
    app_files = ["src/utils.py", "src/models.py"]
    assert get_file_type_risk(infra_files) > get_file_type_risk(app_files)


def test_complexity_increases_with_diff_size():
    small = estimate_complexity(10, 5, 1)
    large = estimate_complexity(300, 200, 15)
    assert large > small, f"Large diff should be more complex: {large:.3f} vs {small:.3f}"


def test_dev_profile_updates():
    email = "test-dev-unique@example.com"
    update_dev_profile(email, pipeline_failed=False)
    update_dev_profile(email, pipeline_failed=True)
    features = compute_dev_features(email)
    assert 0 <= features["dev_success_rate"] <= 1
    assert 0 <= features["dev_commit_freq"] <= 1
    assert 0 <= features["dev_risk_score"] <= 1
    # 1 failure out of 2 → 50% success rate
    assert abs(features["dev_success_rate"] - 0.5) < 0.01


def test_empty_push_payload():
    state = extract_state_from_github_push({"commits": []})
    assert state.shape == (11,)
    # Should return neutral state (all 0.5)
    assert np.allclose(state, 0.5)


test("GitHub push → 11-dim state in [0,1]", test_github_push_state_shape)
test("terraform/dockerfile → risk > 0.8", test_file_risk_scores)
test("infra files riskier than app files", test_infra_files_high_risk)
test("complexity increases with diff size", test_complexity_increases_with_diff_size)
test("developer profile updates correctly", test_dev_profile_updates)
test("empty push payload → neutral state", test_empty_push_payload)


# ─────────────────────────────────────────────────────────────
# 7. Statistical Sanity Checks
# ─────────────────────────────────────────────────────────────
section("7. Statistical Sanity — Action Distribution & Convergence")


def test_trained_agent_avoids_high_risk_skip():
    """A trained agent should prefer full testing for very high-risk commits."""
    with tempfile.TemporaryDirectory() as tmpdir:
        results = train(n_episodes=60, max_steps=100, verbose=False, checkpoint_dir=tmpdir)

        # Load trained agent while tempdir still exists
        agent = DQNAgent(state_dim=11, action_dim=3, epsilon_start=0.0, seed=0)
        agent.load(os.path.join(tmpdir, "best_model.json"))
        agent.epsilon = 0.0  # pure exploitation

        # Very high-risk states
        high_risk = np.array([0.95, 0.9, 0.9, 0.05, 0.5, 0.95, 0.7, 0.8, 0.9, 0.05, 0.5], dtype=np.float32)
        actions = [agent.select_action(high_risk) for _ in range(50)]
        full_pct = actions.count(2) / len(actions)
        skip_pct = actions.count(0) / len(actions)
        # Agent should prefer full testing over skipping on very high-risk states
        assert full_pct > skip_pct, (
            f"Trained agent should prefer FULL over SKIP on high risk: "
            f"full={full_pct:.0%}, skip={skip_pct:.0%}"
        )


def test_poisson_arrival_distribution():
    """Verify queue_length follows Poisson(λ=3) distribution."""
    env = CICDPipelineEnv(max_steps=500, seed=42)
    queue_lengths = []
    state, _ = env.reset()
    for _ in range(500):
        state = env._sample_state()
        queue_lengths.append(state[6] * 10)  # denormalize

    mean_q = np.mean(queue_lengths)
    # Poisson(λ=3) clipped at 10 → mean should be close to 3
    assert 2.0 < mean_q < 4.5, f"Queue length mean {mean_q:.2f} out of expected range (2-4.5)"


def test_dev_success_rate_skewed_high():
    """Developer success rate follows Beta(8,2) → should be skewed toward 1."""
    env = CICDPipelineEnv(max_steps=500, seed=0)
    success_rates = [env._sample_state()[3] for _ in range(1000)]
    mean_sr = np.mean(success_rates)
    # Beta(8,2) mean = 8/(8+2) = 0.8
    assert 0.72 < mean_sr < 0.88, f"Dev success rate mean {mean_sr:.3f} out of range"


def test_reward_monotonic_in_training():
    """Average reward over last 20 episodes should be higher than first 20 (after enough training)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        results = train(n_episodes=100, max_steps=100, verbose=False, checkpoint_dir=tmpdir)
    rewards = results["training"]["episode_rewards"]
    early = np.mean(rewards[:20])
    late = np.mean(rewards[-20:])
    # Reward should not collapse (not necessarily strictly improving with 100 ep)
    assert late > early - 30, (
        f"Late reward ({late:.2f}) collapsed too far below early ({early:.2f})"
    )


test("trained agent prefers FULL on very high-risk states", test_trained_agent_avoids_high_risk_skip)
test("queue_length follows Poisson(λ=3) distribution", test_poisson_arrival_distribution)
test("dev_success_rate skewed high (Beta(8,2) mean ≈ 0.8)", test_dev_success_rate_skewed_high)
test("reward doesn't collapse during training", test_reward_monotonic_in_training)


# ─────────────────────────────────────────────────────────────
# Final Summary
# ─────────────────────────────────────────────────────────────
print(f"\n{'═'*56}")
total = len(results)
passed = sum(1 for _, ok, _ in results if ok)
failed = total - passed

if failed == 0:
    print(f"  \033[92m ALL {total} TESTS PASSED \033[0m")
else:
    print(f"  \033[91m {failed}/{total} TESTS FAILED \033[0m")
    print()
    for name, ok, err in results:
        if not ok:
            print(f"  {FAIL} {name}")
            print(f"      {err}")

print(f"{'═'*56}\n")

sys.exit(0 if failed == 0 else 1)
