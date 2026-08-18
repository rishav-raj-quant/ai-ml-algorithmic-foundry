r"""
Deep Q-Networks (DQN) with Experience Replay & Target Network Synchronization.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple
import numpy as np


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """Cyclic Experience Replay Buffer."""

    def __init__(self, capacity: int = 10000, seed: int = 42) -> None:
        self.buffer: Deque[Transition] = deque(maxlen=capacity)
        self.rng = np.random.RandomState(seed)

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
        states = np.array([self.buffer[i].state for i in indices])
        actions = np.array([self.buffer[i].action for i in indices])
        rewards = np.array([self.buffer[i].reward for i in indices])
        next_states = np.array([self.buffer[i].next_state for i in indices])
        dones = np.array([self.buffer[i].done for i in indices], dtype=float)

        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)


class QNetworkLinear:
    """Linear Parametric Function Approximator Q(s, a; W) = s W."""

    def __init__(self, state_dim: int, action_dim: int, seed: int = 42) -> None:
        rng = np.random.RandomState(seed)
        self.W = rng.normal(0, np.sqrt(2.0 / state_dim), size=(state_dim, action_dim))
        self.b = np.zeros(action_dim)

    def forward(self, state: np.ndarray) -> np.ndarray:
        return state @ self.W + self.b


class DeepQNetworkAgent:
    r"""
    DQN Agent with Target Network Polyak averaging:
        \theta_{\text{target}} \leftarrow \tau \theta + (1 - \tau) \theta_{\text{target}}
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lr: float = 1e-2,
        gamma: float = 0.99,
        tau: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.action_dim = action_dim
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.lr = float(lr)

        self.q_net = QNetworkLinear(state_dim, action_dim, seed=seed)
        self.target_net = QNetworkLinear(state_dim, action_dim, seed=seed)
        self.target_net.W = self.q_net.W.copy()
        self.target_net.b = self.q_net.b.copy()

        self.replay_buffer = ReplayBuffer(capacity=5000, seed=seed)
        self.rng = np.random.RandomState(seed)

    def select_action(self, state: np.ndarray, epsilon: float = 0.05) -> int:
        if self.rng.rand() < epsilon:
            return int(self.rng.choice(self.action_dim))
        q_vals = self.q_net.forward(state.reshape(1, -1))[0]
        return int(np.argmax(q_vals))

    def train_step(self, batch_size: int = 32) -> float:
        if len(self.replay_buffer) < batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)

        # Q(s, a)
        q_vals = self.q_net.forward(states)
        q_pred = q_vals[np.arange(batch_size), actions]

        # Target: y = r + gamma * max_a' Q_target(s', a') * (1 - done)
        next_q = self.target_net.forward(next_states)
        max_next_q = np.max(next_q, axis=1)
        targets = rewards + self.gamma * max_next_q * (1.0 - dones)

        # MSE Loss: 1/(2B) * sum (q_pred - target)^2
        errors = q_pred - targets
        loss = 0.5 * float(np.mean(errors ** 2))

        # Gradient update for linear Q network: dL/dW = 1/B * states^T grad_q
        grad_q = np.zeros_like(q_vals)
        grad_q[np.arange(batch_size), actions] = errors / batch_size

        self.q_net.W -= self.lr * (states.T @ grad_q)
        self.q_net.b -= self.lr * np.sum(grad_q, axis=0)

        # Polyak target update
        self.target_net.W = self.tau * self.q_net.W + (1.0 - self.tau) * self.target_net.W
        self.target_net.b = self.tau * self.q_net.b + (1.0 - self.tau) * self.target_net.b

        return loss
