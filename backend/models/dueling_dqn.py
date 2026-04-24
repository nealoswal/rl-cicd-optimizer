"""
backend/models/dueling_dqn.py

Dueling DQN — Wang et al., 2016 (https://arxiv.org/abs/1511.06581)

Splits the Q-network into two streams:
  - Value stream V(s):       scalar — how good is this state?
  - Advantage stream A(s,a): per-action advantage over the average

Combined as:
  Q(s,a) = V(s) + A(s,a) − mean_a'[A(s,a')]

This lets the network learn the state value independently from
per-action advantages — especially useful when actions don't
affect the environment much (i.e., "skip testing" on safe commits).

Usage:
    agent = DQNAgent(state_dim=11, action_dim=3)
    # Replace online/target nets:
    agent.online_net = DuelingQNetwork(state_dim=11, action_dim=3)
    agent.target_net = DuelingQNetwork(state_dim=11, action_dim=3)
    agent.target_net.copy_weights_from(agent.online_net)
"""
import numpy as np
from typing import Optional
from models.dqn_agent import DenseLayer, relu, AdamOptimizer


class DuelingQNetwork:
    """
    Dueling Q-network: shared encoder → (value head + advantage head).

    Architecture:
      Input (11)
        → Shared: 128 → ReLU → 128 → ReLU
        → Value head:     64 → ReLU → 1
        → Advantage head: 64 → ReLU → 3

      Q(s,a) = V(s) + A(s,a) − mean(A)
    """

    def __init__(
        self,
        state_dim: int = 11,
        action_dim: int = 3,
        rng: Optional[np.random.Generator] = None,
    ):
        if rng is None:
            rng = np.random.default_rng(42)

        self.action_dim = action_dim

        # Shared encoder
        self.shared = [
            DenseLayer(state_dim, 128, rng),
            DenseLayer(128, 128, rng),
        ]

        # Value stream: 128 → 64 → 1
        self.value_layers = [
            DenseLayer(128, 64, rng),
            DenseLayer(64, 1, rng),
        ]

        # Advantage stream: 128 → 64 → action_dim
        self.advantage_layers = [
            DenseLayer(128, 64, rng),
            DenseLayer(64, action_dim, rng),
        ]

        self._shared_acts: list = []
        self._value_acts: list = []
        self._advantage_acts: list = []

    @property
    def layers(self):
        """All layers — used by AdamOptimizer."""
        return self.shared + self.value_layers + self.advantage_layers

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x: (batch, state_dim)
        returns: Q-values (batch, action_dim)
        """
        self._shared_acts = []
        h = x
        for layer in self.shared:
            z = layer.forward(h)
            h = relu(z)
            self._shared_acts.append((z, h))

        shared_out = h

        # Value stream
        self._value_acts = []
        hv = shared_out
        for i, layer in enumerate(self.value_layers[:-1]):
            z = layer.forward(hv)
            hv = relu(z)
            self._value_acts.append((z, hv))
        V = self.value_layers[-1].forward(hv)  # (batch, 1)

        # Advantage stream
        self._advantage_acts = []
        ha = shared_out
        for i, layer in enumerate(self.advantage_layers[:-1]):
            z = layer.forward(ha)
            ha = relu(z)
            self._advantage_acts.append((z, ha))
        A = self.advantage_layers[-1].forward(ha)  # (batch, action_dim)

        # Combine: Q = V + A - mean(A)
        Q = V + A - A.mean(axis=1, keepdims=True)
        self._last_V = V
        self._last_A = A
        self._last_Q = Q
        return Q

    def backward(self, grad_Q: np.ndarray):
        """Backprop through dueling combination and both streams."""
        batch = grad_Q.shape[0]

        # Gradient of Q = V + A - mean(A) w.r.t. A:
        # dQ/dA[i] = δ[i] - (1/action_dim)  [for each action i]
        scale = 1.0 / self.action_dim
        grad_A = grad_Q - grad_Q.mean(axis=1, keepdims=True)  # (batch, action_dim)
        grad_V = grad_Q.sum(axis=1, keepdims=True)             # (batch, 1)

        # Backprop advantage stream
        g = grad_A
        g = self.advantage_layers[-1].backward(g)
        for i in reversed(range(len(self.advantage_layers) - 1)):
            z, h = self._advantage_acts[i]
            g = g * (z > 0)
            g = self.advantage_layers[i].backward(g)
        grad_shared_from_A = g

        # Backprop value stream
        g = grad_V
        g = self.value_layers[-1].backward(g)
        for i in reversed(range(len(self.value_layers) - 1)):
            z, h = self._value_acts[i]
            g = g * (z > 0)
            g = self.value_layers[i].backward(g)
        grad_shared_from_V = g

        # Combined gradient into shared encoder
        g = grad_shared_from_A + grad_shared_from_V
        for i in reversed(range(len(self.shared))):
            z, h = self._shared_acts[i]
            g = g * (z > 0)
            g = self.shared[i].backward(g)

    def copy_weights_from(self, other: "DuelingQNetwork"):
        for sl, ol in zip(self.shared, other.shared):
            sl.W = ol.W.copy(); sl.b = ol.b.copy()
        for sl, ol in zip(self.value_layers, other.value_layers):
            sl.W = ol.W.copy(); sl.b = ol.b.copy()
        for sl, ol in zip(self.advantage_layers, other.advantage_layers):
            sl.W = ol.W.copy(); sl.b = ol.b.copy()

    def save(self, path: str):
        import json
        data = {
            "shared": [{"W": l.W.tolist(), "b": l.b.tolist()} for l in self.shared],
            "value": [{"W": l.W.tolist(), "b": l.b.tolist()} for l in self.value_layers],
            "advantage": [{"W": l.W.tolist(), "b": l.b.tolist()} for l in self.advantage_layers],
        }
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path: str):
        import json
        with open(path) as f:
            data = json.load(f)
        for layer, d in zip(self.shared, data["shared"]):
            layer.W = np.array(d["W"], dtype=np.float32)
            layer.b = np.array(d["b"], dtype=np.float32)
        for layer, d in zip(self.value_layers, data["value"]):
            layer.W = np.array(d["W"], dtype=np.float32)
            layer.b = np.array(d["b"], dtype=np.float32)
        for layer, d in zip(self.advantage_layers, data["advantage"]):
            layer.W = np.array(d["W"], dtype=np.float32)
            layer.b = np.array(d["b"], dtype=np.float32)


class DuelingDQNAgent:
    """
    DQN agent using Dueling architecture + Prioritized Experience Replay.
    Interface-compatible with DQNAgent.
    """

    def __init__(
        self,
        state_dim: int = 11,
        action_dim: int = 3,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        buffer_size: int = 10_000,
        target_update_freq: int = 100,
        per_alpha: float = 0.6,
        per_beta_start: float = 0.4,
        seed: int = 42,
    ):
        from models.replay_buffer_prioritized import PrioritizedReplayBuffer

        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.rng = np.random.default_rng(seed)

        self.online_net = DuelingQNetwork(state_dim, action_dim, self.rng)
        self.target_net = DuelingQNetwork(state_dim, action_dim, self.rng)
        self.target_net.copy_weights_from(self.online_net)

        self.replay_buffer = PrioritizedReplayBuffer(
            capacity=buffer_size,
            alpha=per_alpha,
            beta_start=per_beta_start,
            beta_steps=buffer_size * 10,
        )
        self.optimizer = AdamOptimizer(self.online_net.layers, lr=lr)

        self.train_step = 0
        self.losses: list = []

    def select_action(self, state: np.ndarray) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.action_dim))
        q = self.online_net.forward(state[np.newaxis, :])[0]
        return int(np.argmax(q))

    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        return self.online_net.forward(state[np.newaxis, :])[0]

    def store(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def update(self) -> Optional[float]:
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones, weights, indices = \
            self.replay_buffer.sample(self.batch_size, self.rng)

        next_q = self.target_net.forward(next_states)
        max_next_q = next_q.max(axis=1)
        targets = rewards + self.gamma * max_next_q * (1.0 - dones)

        q_all = self.online_net.forward(states)
        q_pred = q_all[np.arange(self.batch_size), actions]
        td_errors = q_pred - targets

        # Weighted MSE loss
        loss = float(np.mean(weights * td_errors ** 2))

        # Update priorities in PER
        self.replay_buffer.update_priorities(indices, td_errors)

        # Backprop
        grad_q = np.zeros_like(q_all)
        grad_q[np.arange(self.batch_size), actions] = \
            2.0 * weights * td_errors / self.batch_size
        self.online_net.backward(grad_q)
        self.optimizer.step()

        self.train_step += 1
        self.losses.append(loss)

        if self.train_step % self.target_update_freq == 0:
            self.target_net.copy_weights_from(self.online_net)

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return loss
