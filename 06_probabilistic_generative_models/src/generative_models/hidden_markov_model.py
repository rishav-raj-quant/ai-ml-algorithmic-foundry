r"""
Hidden Markov Models (HMM): Viterbi Decoding, Forward-Backward & Baum-Welch EM.

Formulations:
- Forward Algorithm: \alpha_t(j) = \sum_i \alpha_{t-1}(i) A_{ij} B_j(o_t)
- Backward Algorithm: \beta_t(i) = \sum_j A_{ij} B_j(o_{t+1}) \beta_{t+1}(j)
- Viterbi Algorithm: \delta_t(j) = \max_i [ \delta_{t-1}(i) A_{ij} ] B_j(o_t)
"""

from typing import List, Optional, Tuple
import numpy as np


class HiddenMarkovModel:
    """Discrete Hidden Markov Model with multinomial emissions."""

    def __init__(self, n_states: int, n_emissions: int, seed: int = 42) -> None:
        self.N = int(n_states)
        self.M = int(n_emissions)
        rng = np.random.RandomState(seed)

        # Initial state distribution pi
        pi = rng.uniform(0.1, 1.0, size=self.N)
        self.pi = pi / np.sum(pi)

        # State transition probability matrix A (N x N)
        A = rng.uniform(0.1, 1.0, size=(self.N, self.N))
        self.A = A / np.sum(A, axis=1, keepdims=True)

        # Emission probability matrix B (N x M)
        B = rng.uniform(0.1, 1.0, size=(self.N, self.M))
        self.B = B / np.sum(B, axis=1, keepdims=True)

    def forward(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Forward Algorithm computing alpha_t(i) = P(o_1, ..., o_t, q_t = S_i).
        """
        T = len(obs)
        alpha = np.zeros((T, self.N))
        alpha[0] = self.pi * self.B[:, obs[0]]

        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * self.B[:, obs[t]]

        log_prob = float(np.log(np.sum(alpha[-1]) + 1e-12))
        return alpha, log_prob

    def backward(self, obs: np.ndarray) -> np.ndarray:
        """
        Backward Algorithm computing beta_t(i) = P(o_{t+1}, ..., o_T | q_t = S_i).
        """
        T = len(obs)
        beta = np.zeros((T, self.N))
        beta[-1] = 1.0

        for t in reversed(range(T - 1)):
            beta[t] = self.A @ (self.B[:, obs[t + 1]] * beta[t + 1])

        return beta

    def viterbi(self, obs: np.ndarray) -> Tuple[List[int], float]:
        """
        Viterbi Dynamic Programming Algorithm finding the most likely hidden state sequence.
        """
        T = len(obs)
        delta = np.zeros((T, self.N))
        psi = np.zeros((T, self.N), dtype=int)

        # Initialization
        delta[0] = np.log(self.pi + 1e-12) + np.log(self.B[:, obs[0]] + 1e-12)

        # Recursion
        for t in range(1, T):
            for j in range(self.N):
                trans_probs = delta[t - 1] + np.log(self.A[:, j] + 1e-12)
                best_prev = int(np.argmax(trans_probs))
                psi[t, j] = best_prev
                delta[t, j] = trans_probs[best_prev] + np.log(self.B[j, obs[t]] + 1e-12)

        # Backtracking
        best_path = [int(np.argmax(delta[-1]))]
        for t in reversed(range(1, T)):
            best_path.insert(0, psi[t, best_path[0]])

        best_score = float(np.max(delta[-1]))
        return best_path, best_score

    def fit_baum_welch(self, obs: np.ndarray, max_iter: int = 50, tol: float = 1e-4) -> "HiddenMarkovModel":
        """
        Baum-Welch Expectation-Maximization parameter estimation.
        """
        T = len(obs)
        for _ in range(max_iter):
            alpha, log_lik = self.forward(obs)
            beta = self.backward(obs)

            # Gamma_t(i) = P(q_t = S_i | O)
            gamma = alpha * beta
            gamma = gamma / (np.sum(gamma, axis=1, keepdims=True) + 1e-12)

            # Xi_t(i, j) = P(q_t = S_i, q_{t+1} = S_j | O)
            xi = np.zeros((T - 1, self.N, self.N))
            for t in range(T - 1):
                num = alpha[t, :, None] * self.A * self.B[None, :, obs[t + 1]] * beta[t + 1, None, :]
                xi[t] = num / (np.sum(num) + 1e-12)

            # Update parameters
            self.pi = gamma[0]
            self.A = np.sum(xi, axis=0) / (np.sum(gamma[:-1], axis=0)[:, None] + 1e-12)
            self.A = self.A / np.sum(self.A, axis=1, keepdims=True)

            for k in range(self.M):
                mask = (obs == k)
                self.B[:, k] = np.sum(gamma[mask], axis=0) / (np.sum(gamma, axis=0) + 1e-12)
            self.B = self.B / np.sum(self.B, axis=1, keepdims=True)

        return self
