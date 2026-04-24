"""
backend/models/replay_buffer_prioritized.py

Prioritized Experience Replay (PER) — Schaul et al., 2015.
Samples transitions with probability proportional to |TD-error|^alpha.
Uses a sum-tree for O(log n) update and sample.

Drop-in replacement for ReplayBuffer:
    agent = DQNAgent(replay_cls=PrioritizedReplayBuffer)
"""
import numpy as np
from typing import Tuple


class SumTree:
    """
    Binary tree where each parent = sum of its children.
    Leaf nodes store transition priorities; internal nodes store sums.
    Supports O(log n) priority update and O(log n) stratified sampling.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity, dtype=np.float64)
        self.data: list = [None] * capacity
        self.write_idx = 0
        self.n_entries = 0

    @property
    def total_priority(self) -> float:
        return float(self.tree[1])

    def _propagate(self, idx: int, delta: float):
        parent = idx >> 1
        while parent >= 1:
            self.tree[parent] += delta
            parent >>= 1

    def update(self, idx: int, priority: float):
        """Update priority of leaf at tree-index idx."""
        delta = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, delta)

    def add(self, priority: float, data) -> int:
        """Insert a new transition with given priority."""
        leaf_idx = self.write_idx + self.capacity
        self.data[self.write_idx] = data
        self.update(leaf_idx, priority)
        self.write_idx = (self.write_idx + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)
        return leaf_idx

    def get(self, cumulative: float) -> Tuple[int, float, any]:
        """
        Find the leaf whose cumulative priority equals the given value.
        Returns (tree_index, priority, data).
        """
        idx = 1
        while idx < self.capacity:
            left = idx << 1
            if cumulative <= self.tree[left]:
                idx = left
            else:
                cumulative -= self.tree[left]
                idx = left + 1
        data_idx = idx - self.capacity
        return idx, float(self.tree[idx]), self.data[data_idx]

    def __len__(self) -> int:
        return self.n_entries


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay with importance-sampling correction.

    Args:
        capacity:   max transitions to store
        alpha:      priority exponent (0=uniform, 1=full prioritization)
        beta_start: initial IS weight exponent (anneals to 1.0)
        beta_steps: steps over which beta anneals to 1.0
        eps:        small constant added to priorities to avoid zero sampling
    """

    def __init__(
        self,
        capacity: int = 10_000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_steps: int = 100_000,
        eps: float = 1e-6,
    ):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.eps = eps
        self._max_priority = 1.0
        self._step = 0

    @property
    def beta(self) -> float:
        """Linearly anneal beta from beta_start → 1.0."""
        frac = min(self._step / self.beta_steps, 1.0)
        return self.beta_start + frac * (1.0 - self.beta_start)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Add transition with max priority (ensures it's sampled at least once)."""
        self.tree.add(self._max_priority ** self.alpha, (state, action, reward, next_state, done))

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Stratified sample batch_size transitions.

        Returns:
            states, actions, rewards, next_states, dones, weights, indices
            where `weights` are IS correction weights and `indices` are
            tree indices for priority updates.
        """
        self._step += 1
        n = len(self.tree)
        if n == 0:
            raise RuntimeError("Cannot sample from empty buffer")

        segment = self.tree.total_priority / batch_size
        indices = np.empty(batch_size, dtype=np.int64)
        priorities = np.empty(batch_size, dtype=np.float64)

        states_list, actions_list, rewards_list, ns_list, dones_list = [], [], [], [], []

        for i in range(batch_size):
            lo = segment * i
            hi = segment * (i + 1)
            val = rng.uniform(lo, hi)
            idx, pri, transition = self.tree.get(val)
            if transition is None:
                # Fallback: sample uniformly from valid range
                val = rng.uniform(0, self.tree.total_priority)
                idx, pri, transition = self.tree.get(val)
            indices[i] = idx
            priorities[i] = pri
            s, a, r, ns, d = transition
            states_list.append(s)
            actions_list.append(a)
            rewards_list.append(r)
            ns_list.append(ns)
            dones_list.append(d)

        # Importance-sampling weights
        min_prob = np.min(priorities) / self.tree.total_priority
        max_weight = (min_prob * n) ** (-self.beta)
        probs = priorities / self.tree.total_priority
        weights = ((probs * n) ** (-self.beta)) / max_weight
        weights = weights.astype(np.float32)

        return (
            np.array(states_list, dtype=np.float32),
            np.array(actions_list, dtype=np.int32),
            np.array(rewards_list, dtype=np.float32),
            np.array(ns_list, dtype=np.float32),
            np.array(dones_list, dtype=np.float32),
            weights,
            indices,
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """Update priorities after a learning step."""
        for idx, err in zip(indices, td_errors):
            priority = (float(np.abs(err)) + self.eps) ** self.alpha
            self.tree.update(int(idx), priority)
            self._max_priority = max(self._max_priority, priority)

    def __len__(self) -> int:
        return len(self.tree)
