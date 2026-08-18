r"""
Support Vector Machines (SVM) via Platt's Sequential Minimal Optimization (SMO).

Solves the dual quadratic programming problem:
    \max_\alpha \sum_{i=1}^n \alpha_i - \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j K(x_i, x_j)
subject to:
    0 \le \alpha_i \le C, \quad \sum_{i=1}^n \alpha_i y_i = 0
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np


class SVMKernel(ABC):
    """Abstract SVM Mercer Kernel."""

    @abstractmethod
    def __call__(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        pass


class LinearKernel(SVMKernel):
    def __call__(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        return x1 @ x2.T


class RBFKernel(SVMKernel):
    """Gaussian Radial Basis Function Kernel K(x, x') = exp(-gamma * ||x - x'||^2)."""

    def __init__(self, gamma: float = 0.5) -> None:
        self.gamma = float(gamma)

    def __call__(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        x1_mat = np.atleast_2d(x1)
        x2_mat = np.atleast_2d(x2)
        x1_sq = np.sum(x1_mat ** 2, axis=1, keepdims=True)
        x2_sq = np.sum(x2_mat ** 2, axis=1, keepdims=True)
        dists_sq = x1_sq + x2_sq.T - 2.0 * (x1_mat @ x2_mat.T)
        return np.exp(- self.gamma * np.maximum(dists_sq, 0.0))


class SupportVectorMachineSMO:
    """
    Dual Support Vector Classifier solved via Platt's SMO heuristic.
    """

    def __init__(
        self,
        C: float = 1.0,
        kernel: Optional[SVMKernel] = None,
        tol: float = 1e-3,
        max_passes: int = 40,
        random_state: int = 42,
    ) -> None:
        self.C = float(C)
        self.kernel = kernel or RBFKernel(gamma=0.5)
        self.tol = float(tol)
        self.max_passes = int(max_passes)
        self.rng = np.random.RandomState(random_state)

        self.alphas: Optional[np.ndarray] = None
        self.b: float = 0.0
        self.support_vectors_: Optional[np.ndarray] = None
        self.support_vector_labels_: Optional[np.ndarray] = None
        self.support_vector_alphas_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SupportVectorMachineSMO":
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        # Map classes to {-1, +1}
        unique_labels = np.unique(y_vec)
        if len(unique_labels) != 2:
            raise ValueError("SVM binary classifier requires exactly 2 classes.")
        y_mapped = np.where(y_vec == unique_labels[1], 1.0, -1.0)

        n, d = X_mat.shape
        alphas = np.zeros(n, dtype=np.float64)
        b = 0.0
        passes = 0

        # Precompute Gram Matrix
        K = self.kernel(X_mat, X_mat)

        def f_x(idx: int) -> float:
            return float(np.sum(alphas * y_mapped * K[:, idx]) + b)

        while passes < self.max_passes:
            num_changed_alphas = 0
            for i in range(n):
                E_i = f_x(i) - y_mapped[i]
                # Check KKT conditions
                if (y_mapped[i] * E_i < -self.tol and alphas[i] < self.C) or (y_mapped[i] * E_i > self.tol and alphas[i] > 0):
                    # Select j != i randomly
                    j = self.rng.choice([idx for idx in range(n) if idx != i])
                    E_j = f_x(j) - y_mapped[j]

                    alpha_i_old = alphas[i]
                    alpha_j_old = alphas[j]

                    # Compute L and H box constraints
                    if y_mapped[i] != y_mapped[j]:
                        L = max(0.0, alphas[j] - alphas[i])
                        H = min(self.C, self.C + alphas[j] - alphas[i])
                    else:
                        L = max(0.0, alphas[i] + alphas[j] - self.C)
                        H = min(self.C, alphas[i] + alphas[j])

                    if np.isclose(L, H):
                        continue

                    # Second derivative of dual objective: eta = 2 * K_ij - K_ii - K_jj
                    eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= 0:
                        continue

                    # Unclipped new alpha_j
                    alpha_j_new = alpha_j_old - (y_mapped[j] * (E_i - E_j)) / eta
                    # Clip alpha_j to [L, H]
                    alpha_j_new = np.clip(alpha_j_new, L, H)

                    if abs(alpha_j_new - alpha_j_old) < 1e-5:
                        continue

                    # Compute new alpha_i
                    alpha_i_new = alpha_i_old + y_mapped[i] * y_mapped[j] * (alpha_j_old - alpha_j_new)

                    # Compute threshold b
                    b1 = b - E_i - y_mapped[i] * (alpha_i_new - alpha_i_old) * K[i, i] - y_mapped[j] * (alpha_j_new - alpha_j_old) * K[i, j]
                    b2 = b - E_j - y_mapped[i] * (alpha_i_new - alpha_i_old) * K[i, j] - y_mapped[j] * (alpha_j_new - alpha_j_old) * K[j, j]

                    if 0 < alpha_i_new < self.C:
                        b = b1
                    elif 0 < alpha_j_new < self.C:
                        b = b2
                    else:
                        b = 0.5 * (b1 + b2)

                    alphas[i] = alpha_i_new
                    alphas[j] = alpha_j_new
                    num_changed_alphas += 1

            if num_changed_alphas == 0:
                passes += 1
            else:
                passes = 0

        # Store support vectors
        sv_idx = alphas > 1e-5
        self.alphas = alphas
        self.b = b
        self.support_vectors_ = X_mat[sv_idx]
        self.support_vector_labels_ = y_mapped[sv_idx]
        self.support_vector_alphas_ = alphas[sv_idx]
        self._classes = unique_labels

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.support_vectors_ is None or len(self.support_vectors_) == 0:
            return np.zeros(len(X))
        K_sv = self.kernel(X, self.support_vectors_)
        return K_sv @ (self.support_vector_alphas_ * self.support_vector_labels_) + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        df = self.decision_function(X)
        pred_binary = np.where(df >= 0, self._classes[1], self._classes[0])
        return pred_binary
