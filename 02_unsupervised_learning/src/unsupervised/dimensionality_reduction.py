r"""
Dimensionality Reduction: PCA, Kernel PCA, SVD & Exact t-Distributed Stochastic Neighbor Embedding (t-SNE).

Formulations:
- PCA: SVD of centered covariance \Sigma = \frac{1}{n} X^T X = V \Lambda V^T
- Kernel PCA: Dual spectral decomposition of centered Gram matrix \tilde{K} = H K H
- t-SNE: Joint probability p_{ij} = \frac{p_{j|i} + p_{i|j}}{2n}, \quad q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{k \neq l} (1 + \|y_k - y_l\|^2)^{-1}}
  Exact gradient: \frac{\partial KL}{\partial y_i} = 4 \sum_j (p_{ij} - q_{ij}) q_{ij} Z (y_i - y_j)
"""

from typing import Optional, Tuple
import numpy as np


class PrincipalComponentAnalysis:
    """Linear Principal Component Analysis (PCA)."""

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = int(n_components)
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "PrincipalComponentAnalysis":
        X_mat = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X_mat, axis=0)
        X_centered = X_mat - self.mean_

        # SVD: X = U S V^T => Principal components are rows of V^T (columns of V)
        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        self.components_ = Vt[:self.n_components]
        self.explained_variance_ = (S[:self.n_components] ** 2) / (X_mat.shape[0] - 1)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.components_ is None or self.mean_ is None:
            raise RuntimeError("Model is not fitted.")
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class KernelPCA:
    """Non-Linear Kernel PCA using RBF kernel and centered Gram matrix."""

    def __init__(self, n_components: int = 2, gamma: float = 0.5) -> None:
        self.n_components = int(n_components)
        self.gamma = float(gamma)
        self.alphas_: Optional[np.ndarray] = None
        self.lambdas_: Optional[np.ndarray] = None
        self.X_fit_: Optional[np.ndarray] = None

    def _rbf_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        x1_sq = np.sum(X1 ** 2, axis=1, keepdims=True)
        x2_sq = np.sum(X2 ** 2, axis=1, keepdims=True)
        dists = x1_sq + x2_sq.T - 2.0 * (X1 @ X2.T)
        return np.exp(- self.gamma * np.maximum(dists, 0.0))

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X_mat = np.asarray(X, dtype=np.float64)
        n = X_mat.shape[0]
        self.X_fit_ = X_mat

        K = self._rbf_kernel(X_mat, X_mat)
        # Center Gram matrix: K_tilde = K - 1_N K - K 1_N + 1_N K 1_N
        one_n = np.ones((n, n)) / n
        K_tilde = K - one_n @ K - K @ one_n + one_n @ K @ one_n

        # Eigendecomposition of symmetric centered matrix
        eigenvals, eigenvecs = np.linalg.eigh(K_tilde)
        # Sort in descending order
        idx = np.argsort(eigenvals)[::-1]
        eigenvals = eigenvals[idx]
        eigenvecs = eigenvecs[:, idx]

        # Select top components and normalize eigenvectors: alpha_k / sqrt(lambda_k)
        top_vals = np.maximum(eigenvals[:self.n_components], 1e-12)
        top_vecs = eigenvecs[:, :self.n_components] / np.sqrt(top_vals)

        self.alphas_ = top_vecs
        self.lambdas_ = top_vals

        return K_tilde @ self.alphas_


class ExactTSNE:
    """
    Exact t-Distributed Stochastic Neighbor Embedding with analytical Barnes-Hut KL gradient.
    """

    def __init__(
        self,
        n_components: int = 2,
        perplexity: float = 30.0,
        n_iter: int = 250,
        learning_rate: float = 100.0,
        random_state: int = 42,
    ) -> None:
        self.n_components = int(n_components)
        self.perplexity = float(perplexity)
        self.n_iter = int(n_iter)
        self.lr = float(learning_rate)
        self.rng = np.random.RandomState(random_state)

    @staticmethod
    def _compute_joint_probabilities(X: np.ndarray, target_perplexity: float) -> np.ndarray:
        n = X.shape[0]
        # Pairwise squared distances
        x_sq = np.sum(X ** 2, axis=1, keepdims=True)
        D = x_sq + x_sq.T - 2.0 * (X @ X.T)
        D = np.maximum(D, 0.0)

        # Binary search for variance sigma_i
        P = np.zeros((n, n), dtype=np.float64)
        target_entropy = np.log(target_perplexity)

        for i in range(n):
            beta_min = -np.inf
            beta_max = np.inf
            beta = 1.0 # 1 / (2 * sigma_i^2)

            d_i = D[i, np.concatenate([np.arange(i), np.arange(i + 1, n)])]

            for _ in range(50):
                p_i = np.exp(- d_i * beta)
                sum_p = np.sum(p_i) + 1e-12
                H = np.log(sum_p) + beta * np.sum(d_i * p_i) / sum_p
                h_diff = H - target_entropy

                if abs(h_diff) < 1e-5:
                    break

                if h_diff > 0:
                    beta_min = beta
                    beta = beta * 2.0 if np.isinf(beta_max) else (beta + beta_max) / 2.0
                else:
                    beta_max = beta
                    beta = beta / 2.0 if np.isinf(beta_min) else (beta + beta_min) / 2.0

            p_full = np.exp(- D[i] * beta)
            p_full[i] = 0.0
            P[i] = p_full / (np.sum(p_full) + 1e-12)

        # Symmetrize joint distribution
        P_sym = (P + P.T) / (2.0 * n)
        return np.maximum(P_sym, 1e-12)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        P = self._compute_joint_probabilities(X, self.perplexity)

        # Initialize low-dimensional embeddings Y ~ N(0, 1e-4)
        Y = self.rng.normal(0, 1e-4, size=(n, self.n_components))
        Y_vel = np.zeros_like(Y)

        momentum = 0.8

        for it in range(self.n_iter):
            # Compute Student-t kernel q_ij = (1 + ||y_i - y_j||^2)^{-1} / Z
            y_sq = np.sum(Y ** 2, axis=1, keepdims=True)
            dist_sq = np.maximum(y_sq + y_sq.T - 2.0 * (Y @ Y.T), 0.0)
            num = 1.0 / (1.0 + dist_sq)
            np.fill_diagonal(num, 0.0)
            Z = np.sum(num) + 1e-12
            Q = np.maximum(num / Z, 1e-12)

            # Analytical KL gradient: dKL/dy_i = 4 * sum_j (P_ij - Q_ij) * (1 + ||y_i - y_j||^2)^{-1} * (y_i - y_j)
            PQ_diff = (P - Q) * num
            grad = 4.0 * (np.diag(np.sum(PQ_diff, axis=1)) @ Y - PQ_diff @ Y)

            # Gradient update with momentum
            Y_vel = momentum * Y_vel - self.lr * grad
            Y += Y_vel
            # Re-center
            Y -= np.mean(Y, axis=0)

        return Y
