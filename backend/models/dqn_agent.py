"""
Deep Q-Network (DQN) implementation using NumPy only.
Implements: Experience Replay, Target Network, Epsilon-Greedy Policy.
"""
import numpy as np
import json
import os
from collections import deque
from typing import Tuple, List, Optional


# ---------------------------------------------------------------------------
# Neural Network Layer Primitives (NumPy)
# ---------------------------------------------------------------------------

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float32)


class DenseLayer:
    """Fully-connected layer with He initialization."""

    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator):
        scale = np.sqrt(2.0 / in_dim)
        self.W = rng.normal(0, scale, (in_dim, out_dim)).astype(np.float32)
        self.b = np.zeros(out_dim, dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        # Adam moments
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        return x @ self.W + self.b

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        self.dW = self._input.T @ grad_out
        self.db = grad_out.sum(axis=0)
        return grad_out @ self.W.T

    def get_weights(self) -> dict:
        return {"W": self.W.tolist(), "b": self.b.tolist()}

    def set_weights(self, d: dict):
        self.W = np.array(d["W"], dtype=np.float32)
        self.b = np.array(d["b"], dtype=np.float32)


class QNetwork:
    """
    3-hidden-layer Q-network: 11 → 128 → 128 → 64 → 3
    Architecture: Dense → ReLU → Dense → ReLU → Dense → ReLU → Dense
    """

    def __init__(self, state_dim: int = 11, action_dim: int = 3,
                 rng: Optional[np.random.Generator] = None):
        if rng is None:
            rng = np.random.default_rng(42)
        self.layers = [
            DenseLayer(state_dim, 128, rng),
            DenseLayer(128, 128, rng),
            DenseLayer(128, 64, rng),
            DenseLayer(64, action_dim, rng),
        ]
        self.activations: list = []

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass. x shape: (batch, state_dim)"""
        self.activations = []
        h = x
        for i, layer in enumerate(self.layers[:-1]):
            z = layer.forward(h)
            h = relu(z)
            self.activations.append((z, h))
        # Final layer: no activation (raw Q-values)
        q = self.layers[-1].forward(h)
        return q

    def backward(self, grad_q: np.ndarray) -> None:
        """Backprop through network, accumulate gradients."""
        g = grad_q
        g = self.layers[-1].backward(g)
        for i in reversed(range(len(self.layers) - 1)):
            z, h = self.activations[i]
            g = g * relu_grad(z)
            g = self.layers[i].backward(g)

    def copy_weights_from(self, other: "QNetwork"):
        for sl, ol in zip(self.layers, other.layers):
            sl.W = ol.W.copy()
            sl.b = ol.b.copy()

    def save(self, path: str):
        data = [layer.get_weights() for layer in self.layers]
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path: str):
        with open(path) as f:
            data = json.load(f)
        for layer, d in zip(self.layers, data):
            layer.set_weights(d)


# ---------------------------------------------------------------------------
# Experience Replay Buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Uniform random experience replay buffer."""

    def __init__(self, capacity: int = 10_000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int, rng: np.random.Generator
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idxs = rng.integers(0, len(self.buffer), size=batch_size)
        batch = [self.buffer[i] for i in idxs]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int32),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ---------------------------------------------------------------------------
# Adam Optimizer
# ---------------------------------------------------------------------------

class AdamOptimizer:
    def __init__(self, layers: List[DenseLayer], lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.layers = layers
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

    def step(self):
        self.t += 1
        bc1 = 1 - self.beta1 ** self.t
        bc2 = 1 - self.beta2 ** self.t
        for layer in self.layers:
            for (param, grad, m, v) in [
                (layer.W, layer.dW, layer.mW, layer.vW),
                (layer.b, layer.db, layer.mb, layer.vb),
            ]:
                m[:] = self.beta1 * m + (1 - self.beta1) * grad
                v[:] = self.beta2 * v + (1 - self.beta2) * grad ** 2
                m_hat = m / bc1
                v_hat = v / bc2
                param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------------------
# DQN Agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """
    DQN Agent with:
      - Online Q-network + Target Q-network
      - Experience Replay Buffer
      - Epsilon-Greedy exploration
      - Adam optimizer
      - Soft/hard target updates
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
        buffer_size: int = 10_000,
        batch_size: int = 64,
        target_update_freq: int = 100,
        seed: int = 42,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.rng = np.random.default_rng(seed)

        self.online_net = QNetwork(state_dim, action_dim, self.rng)
        self.target_net = QNetwork(state_dim, action_dim, self.rng)
        self.target_net.copy_weights_from(self.online_net)

        self.replay_buffer = ReplayBuffer(capacity=buffer_size)
        self.optimizer = AdamOptimizer(self.online_net.layers, lr=lr)

        self.train_step = 0
        self.losses: List[float] = []
        self.q_values_history: List[List[float]] = []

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

        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.batch_size, self.rng)

        # Target Q-values (Bellman)
        next_q = self.target_net.forward(next_states)
        max_next_q = next_q.max(axis=1)
        targets = rewards + self.gamma * max_next_q * (1.0 - dones)

        # Online Q-values
        q_all = self.online_net.forward(states)
        q_pred = q_all[np.arange(self.batch_size), actions]

        # MSE loss + gradient
        td_errors = q_pred - targets
        loss = float(np.mean(td_errors ** 2))

        # Backprop: gradient of MSE w.r.t. Q-values
        grad_q = np.zeros_like(q_all)
        grad_q[np.arange(self.batch_size), actions] = \
            2.0 * td_errors / self.batch_size

        self.online_net.backward(grad_q)
        self.optimizer.step()

        self.train_step += 1
        self.losses.append(loss)

        # Update target network
        if self.train_step % self.target_update_freq == 0:
            self.target_net.copy_weights_from(self.online_net)

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return loss

    def save(self, path: str):
        self.online_net.save(path)
        meta_path = path.replace(".json", "_meta.json")
        with open(meta_path, "w") as f:
            json.dump({
                "epsilon": self.epsilon,
                "train_step": self.train_step,
                "losses": self.losses[-500:],
            }, f)

    def load(self, path: str):
        self.online_net.load(path)
        self.target_net.copy_weights_from(self.online_net)
        meta_path = path.replace(".json", "_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.epsilon = meta.get("epsilon", self.epsilon_end)
            self.train_step = meta.get("train_step", 0)
            self.losses = meta.get("losses", [])
