r"""
Tabular Markov Decision Processes (MDP): Value Iteration, Policy Iteration, Q-Learning & SARSA.

Bellman Equations:
- Value Iteration: V_{k+1}(s) = \max_a \sum_{s'} P(s' | s, a) [ R(s, a, s') + \gamma V_k(s') ]
- Q-Learning (Off-Policy): Q(s, a) \leftarrow Q(s, a) + \alpha [ r + \gamma \max_{a'} Q(s', a') - Q(s, a) ]
- SARSA (On-Policy): Q(s, a) \leftarrow Q(s, a) + \alpha [ r + \gamma Q(s', a') - Q(s, a) ]
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


class ValueIteration:
    """Exact Value Iteration Dynamic Programming solver for known MDPs."""

    def __init__(self, n_states: int, n_actions: int, gamma: float = 0.95, tol: float = 1e-6) -> None:
        self.n_s = n_states
        self.n_a = n_actions
        self.gamma = float(gamma)
        self.tol = float(tol)

    def solve(
        self,
        transitions: np.ndarray, # (n_states, n_actions, n_states)
        rewards: np.ndarray,     # (n_states, n_actions, n_states)
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (optimal_values, optimal_policy).
        """
        V = np.zeros(self.n_s, dtype=np.float64)

        while True:
            # Q(s, a) = sum_{s'} P(s'|s,a) * [R(s,a,s') + gamma * V(s')]
            Q = np.sum(transitions * (rewards + self.gamma * V[None, None, :]), axis=-1)
            V_new = np.max(Q, axis=-1)

            if np.max(np.abs(V_new - V)) < self.tol:
                V = V_new
                break
            V = V_new

        Q_final = np.sum(transitions * (rewards + self.gamma * V[None, None, :]), axis=-1)
        policy = np.argmax(Q_final, axis=-1)
        return V, policy


class PolicyIteration:
    """Exact Policy Iteration DP solver: Policy Evaluation + Policy Improvement."""

    def __init__(self, n_states: int, n_actions: int, gamma: float = 0.95) -> None:
        self.n_s = n_states
        self.n_a = n_actions
        self.gamma = float(gamma)

    def solve(self, transitions: np.ndarray, rewards: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        policy = np.zeros(self.n_s, dtype=int)
        V = np.zeros(self.n_s)

        while True:
            # 1. Policy Evaluation (solving linear system: (I - gamma * P_pi) V = R_pi)
            P_pi = np.zeros((self.n_s, self.n_s))
            R_pi = np.zeros(self.n_s)
            for s in range(self.n_s):
                a = policy[s]
                P_pi[s] = transitions[s, a]
                R_pi[s] = np.sum(transitions[s, a] * rewards[s, a])

            V = np.linalg.solve(np.eye(self.n_s) - self.gamma * P_pi, R_pi)

            # 2. Policy Improvement
            Q = np.sum(transitions * (rewards + self.gamma * V[None, None, :]), axis=-1)
            new_policy = np.argmax(Q, axis=-1)

            if np.array_equal(policy, new_policy):
                break
            policy = new_policy

        return V, policy


class TabularQLearning:
    """Model-Free Off-Policy Temporal Difference Q-Learning."""

    def __init__(self, n_states: int, n_actions: int, lr: float = 0.1, gamma: float = 0.95, eps: float = 0.1, seed: int = 42) -> None:
        self.n_s = n_states
        self.n_a = n_actions
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.rng = np.random.RandomState(seed)

    def select_action(self, state: int) -> int:
        if self.rng.rand() < self.eps:
            return int(self.rng.choice(self.n_a))
        return int(np.argmax(self.Q[state]))

    def update(self, s: int, a: int, r: float, s_next: int, done: bool) -> None:
        target = r if done else r + self.gamma * np.max(self.Q[s_next])
        self.Q[s, a] += self.lr * (target - self.Q[s, a])


class SarsaAgent:
    """Model-Free On-Policy Temporal Difference SARSA."""

    def __init__(self, n_states: int, n_actions: int, lr: float = 0.1, gamma: float = 0.95, eps: float = 0.1, seed: int = 42) -> None:
        self.n_s = n_states
        self.n_a = n_actions
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.Q = np.zeros((n_states, n_actions), dtype=np.float64)
        self.rng = np.random.RandomState(seed)

    def select_action(self, state: int) -> int:
        if self.rng.rand() < self.eps:
            return int(self.rng.choice(self.n_a))
        return int(np.argmax(self.Q[state]))

    def update(self, s: int, a: int, r: float, s_next: int, a_next: int, done: bool) -> None:
        target = r if done else r + self.gamma * self.Q[s_next, a_next]
        self.Q[s, a] += self.lr * (target - self.Q[s, a])
