r"""
Large-Scale Recommender Systems: Alternating Least Squares (ALS) & Dual-Encoder Two-Tower Retrieval.

Formulations:
- Implicit ALS Matrix Factorization (Hu, Koren, Volinsky 2008):
    \min_{u, v} \sum_{i, j} c_{ij} (p_{ij} - u_i^T v_j)^2 + \lambda \left( \sum_i \|u_i\|^2 + \sum_j \|v_j\|^2 \right)
- Two-Tower Inner Product Retrieval:
    P(item_j | user_i) = \frac{\exp( \langle \psi(x_i^u), \phi(x_j^v) \rangle / \tau )}{\sum_k \exp( \langle \psi(x_i^u), \phi(x_k^v) \rangle / \tau )}
"""

from typing import List, Tuple
import numpy as np


class MatrixFactorizationALS:
    """Implicit Alternating Least Squares (ALS) Collaborative Filtering."""

    def __init__(self, n_factors: int = 16, n_iter: int = 15, reg: float = 0.1, alpha_conf: float = 40.0, seed: int = 42) -> None:
        self.k = int(n_factors)
        self.n_iter = int(n_iter)
        self.reg = float(reg)
        self.alpha = float(alpha_conf)
        self.seed = int(seed)

        self.user_factors_: Optional[np.ndarray] = None
        self.item_factors_: Optional[np.ndarray] = None

    def fit(self, interaction_matrix: np.ndarray) -> "MatrixFactorizationALS":
        R = np.asarray(interaction_matrix, dtype=np.float64)
        n_users, n_items = R.shape
        # Confidence C = 1 + alpha * R, Preference P = 1(R > 0)
        C = 1.0 + self.alpha * R
        P = (R > 0).astype(float)

        rng = np.random.RandomState(self.seed)
        U = rng.normal(0, 0.01, size=(n_users, self.k))
        V = rng.normal(0, 0.01, size=(n_items, self.k))

        for _ in range(self.n_iter):
            # 1. Update User Factors U
            VtV = V.T @ V
            for u in range(n_users):
                Cu = np.diag(C[u] - 1.0)
                A = VtV + V.T @ Cu @ V + self.reg * np.eye(self.k)
                b = V.T @ (C[u] * P[u])
                U[u] = np.linalg.solve(A, b)

            # 2. Update Item Factors V
            UtU = U.T @ U
            for i in range(n_items):
                Ci = np.diag(C[:, i] - 1.0)
                A = UtU + U.T @ Ci @ U + self.reg * np.eye(self.k)
                b = U.T @ (C[:, i] * P[:, i])
                V[i] = np.linalg.solve(A, b)

        self.user_factors_ = U
        self.item_factors_ = V
        return self

    def predict_user_scores(self, user_id: int) -> np.ndarray:
        return self.user_factors_[user_id] @ self.item_factors_.T


class TwoTowerVectorRetrieval:
    """Dual-Encoder Two-Tower Retrieval Architecture for Candidate Search."""

    def __init__(self, user_dim: int, item_dim: int, embedding_dim: int = 16, seed: int = 42) -> None:
        self.emb_dim = embedding_dim
        rng = np.random.RandomState(seed)

        # User Tower weights
        scale_u = np.sqrt(2.0 / user_dim)
        self.W_user = rng.normal(0, scale_u, size=(user_dim, embedding_dim))

        # Item Tower weights
        scale_i = np.sqrt(2.0 / item_dim)
        self.W_item = rng.normal(0, scale_i, size=(item_dim, embedding_dim))

    def encode_user(self, user_features: np.ndarray) -> np.ndarray:
        raw_emb = user_features @ self.W_user
        # Unit sphere L2 normalization
        norms = np.linalg.norm(raw_emb, axis=-1, keepdims=True)
        return raw_emb / np.maximum(norms, 1e-12)

    def encode_item(self, item_features: np.ndarray) -> np.ndarray:
        raw_emb = item_features @ self.W_item
        norms = np.linalg.norm(raw_emb, axis=-1, keepdims=True)
        return raw_emb / np.maximum(norms, 1e-12)

    def retrieve_top_k(self, user_features: np.ndarray, item_features: np.ndarray, top_k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes cosine similarity matrix via dot product of normalized representations.
        """
        user_embs = self.encode_user(user_features) # (N_u, d)
        item_embs = self.encode_item(item_features) # (N_i, d)

        sim_matrix = user_embs @ item_embs.T # (N_u, N_i)
        top_indices = np.argsort(- sim_matrix, axis=-1)[:, :top_k]
        top_scores = np.take_along_axis(sim_matrix, top_indices, axis=-1)

        return top_indices, top_scores
