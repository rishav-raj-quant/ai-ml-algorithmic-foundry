r"""
Policy Gradient Algorithms: REINFORCE, Advantage Actor-Critic (A2C) & Proximal Policy Optimization (PPO).

Formulations:
- Policy Gradient: \nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} [ \nabla_\theta \log \pi_\theta(a|s) \hat{A}(s, a) ]
- PPO Clipped Objective: L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \hat{A}_t \right) \right]
- GAE Advantage: \hat{A}_t^{\text{GAE}} = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}^V
"""

from typing import List, Tuple
import numpy as np


class REINFORCEAgent:
    """Monte Carlo Policy Gradient (Williams, 1992)."""

    def __init__(self, state_dim: int, action_dim: int, lr: float = 0.01, gamma: float = 0.99, seed: int = 42) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.rng = np.random.RandomState(seed)

        # Linear Softmax Policy parameters: \pi(a|s) = \text{softmax}(s W)
        self.W = self.rng.normal(0, 0.1, size=(state_dim, action_dim))

    def get_action_probs(self, state: np.ndarray) -> np.ndarray:
        logits = state @ self.W
        exp_l = np.exp(logits - np.max(logits))
        return exp_l / np.sum(exp_l)

    def select_action(self, state: np.ndarray) -> int:
        probs = self.get_action_probs(state)
        return int(self.rng.choice(self.action_dim, p=probs))

    def train_episode(self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray) -> float:
        T = len(rewards)
        # Compute discounted returns G_t = sum_{k=t}^T gamma^{k-t} r_k
        returns = np.zeros(T)
        g = 0.0
        for t in reversed(range(T)):
            g = rewards[t] + self.gamma * g
            returns[t] = g

        # Standardize returns for baseline variance reduction
        if T > 1:
            returns = (returns - np.mean(returns)) / (np.std(returns) + 1e-8)

        # Policy gradient update: dJ/dW = sum_t (grad_log_pi * G_t)
        grad_W = np.zeros_like(self.W)
        for t in range(T):
            probs = self.get_action_probs(states[t])
            # grad log pi(a|s) = s^T (1_{a} - probs)
            d_logits = - probs
            d_logits[actions[t]] += 1.0
            grad_W += np.outer(states[t], d_logits) * returns[t]

        self.W += self.lr * (grad_W / T)
        return float(np.mean(returns))


class ActorCriticA2C:
    """Advantage Actor-Critic (A2C) with Temporal Difference error baseline."""

    def __init__(self, state_dim: int, action_dim: int, lr_actor: float = 0.01, lr_critic: float = 0.02, gamma: float = 0.99, seed: int = 42) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr_actor = float(lr_actor)
        self.lr_critic = float(lr_critic)
        self.gamma = float(gamma)
        self.rng = np.random.RandomState(seed)

        self.W_actor = self.rng.normal(0, 0.1, size=(state_dim, action_dim))
        self.W_critic = self.rng.normal(0, 0.1, size=(state_dim, 1))

    def get_action_probs(self, state: np.ndarray) -> np.ndarray:
        logits = state @ self.W_actor
        exp_l = np.exp(logits - np.max(logits))
        return exp_l / np.sum(exp_l)

    def value(self, state: np.ndarray) -> float:
        return float(state @ self.W_critic)

    def step_update(self, s: np.ndarray, a: int, r: float, s_next: np.ndarray, done: bool) -> float:
        v_s = self.value(s)
        v_next = 0.0 if done else self.value(s_next)
        
        # TD Advantage: delta = r + gamma * V(s') - V(s)
        td_error = r + self.gamma * v_next - v_s

        # Critic update: min (V(s) - target)^2 => grad = - 2 * td_error * s
        self.W_critic += self.lr_critic * td_error * s[:, None]

        # Actor update: grad log pi * advantage
        probs = self.get_action_probs(s)
        d_logits = - probs
        d_logits[a] += 1.0
        self.W_actor += self.lr_actor * np.outer(s, d_logits) * td_error

        return td_error


class ProximalPolicyOptimization:
    """
    Proximal Policy Optimization (PPO-Clip) with Generalized Advantage Estimation (GAE).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        clip_ratio: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        lr: float = 0.01,
        seed: int = 42,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.clip_eps = float(clip_ratio)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.lr = float(lr)
        self.rng = np.random.RandomState(seed)

        self.W = self.rng.normal(0, 0.1, size=(state_dim, action_dim))

    def get_action_probs(self, state: np.ndarray) -> np.ndarray:
        logits = state @ self.W
        exp_l = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return exp_l / np.sum(exp_l, axis=-1, keepdims=True)

    def compute_gae(self, rewards: np.ndarray, values: np.ndarray, dones: np.ndarray) -> np.ndarray:
        """Computes Generalized Advantage Estimator A_t^{GAE(gamma, lambda)}."""
        T = len(rewards)
        advantages = np.zeros(T)
        last_gae = 0.0

        for t in reversed(range(T)):
            next_val = values[t + 1] if t + 1 < T else 0.0
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae = delta + self.gamma * self.lam * next_non_terminal * last_gae
            advantages[t] = last_gae

        return advantages

    def update_policy(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        old_log_probs: np.ndarray,
        advantages: np.ndarray,
        n_epochs: int = 5,
    ) -> float:
        """
        Maximizes PPO clipped surrogate objective:
            L^{CLIP}(theta) = E [ min( r_t A_t, clip(r_t, 1-eps, 1+eps) A_t ) ]
        """
        N = len(states)
        # Normalize advantages
        adv_norm = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

        total_loss = 0.0
        for _ in range(n_epochs):
            probs = self.get_action_probs(states)
            current_probs = probs[np.arange(N), actions]
            current_log_probs = np.log(np.maximum(current_probs, 1e-12))

            # Importance sampling ratio: r_t = exp(log pi_new - log pi_old)
            ratio = np.exp(current_log_probs - old_log_probs)

            # Clipped surrogate objective
            surr1 = ratio * adv_norm
            surr2 = np.clip(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_norm
            obj = np.minimum(surr1, surr2)
            total_loss = float(np.mean(obj))

            # Gradient update
            grad_W = np.zeros_like(self.W)
            for i in range(N):
                d_logits = - probs[i]
                d_logits[actions[i]] += 1.0
                grad_W += np.outer(states[i], d_logits) * obj[i]

            self.W += self.lr * (grad_W / N)

        return total_loss
