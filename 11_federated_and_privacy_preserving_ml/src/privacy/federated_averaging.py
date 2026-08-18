r"""
Federated Optimization: Federated Averaging (FedAvg) & Federated Proximal (FedProx).

Formulations:
- FedAvg Aggregation:
    w_{t+1} = \sum_{k=1}^K \frac{n_k}{N} w_{t+1}^k
- FedProx Local Objective (Li et al., 2020):
    \min_w F_k(w) + \frac{\mu}{2} \|w - w_t\|^2
"""

from typing import List, Tuple
import numpy as np


class FederatedClientFedAvg:
    """FedAvg Local Client executing E local SGD epochs."""

    def __init__(self, client_id: int, X: np.ndarray, y: np.ndarray, lr: float = 0.05) -> None:
        self.id = client_id
        self.X = np.asarray(X, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.lr = float(lr)
        self.n_samples = len(self.X)

    def local_train(self, global_weights: np.ndarray, epochs: int = 3) -> np.ndarray:
        w = global_weights.copy()
        N = self.n_samples

        for _ in range(epochs):
            # Compute gradient of MSE: 1/N * X^T (X w - y)
            preds = self.X @ w
            grad = self.X.T @ (preds - self.y) / N
            w -= self.lr * grad

        return w


class FederatedClientFedProx(FederatedClientFedAvg):
    r"""
    FedProx Local Client with proximal regularizer \frac{\mu}{2} \|w - w_t\|^2 to handle non-IID system heterogeneity.
    """

    def __init__(self, client_id: int, X: np.ndarray, y: np.ndarray, lr: float = 0.05, mu: float = 0.1) -> None:
        super().__init__(client_id, X, y, lr)
        self.mu = float(mu)

    def local_train(self, global_weights: np.ndarray, epochs: int = 3) -> np.ndarray:
        w = global_weights.copy()
        w_global = global_weights.copy()
        N = self.n_samples

        for _ in range(epochs):
            preds = self.X @ w
            grad_f = self.X.T @ (preds - self.y) / N
            # Proximal gradient term: mu * (w - w_global)
            grad_prox = self.mu * (w - w_global)
            w -= self.lr * (grad_f + grad_prox)

        return w


class FederatedServer:
    """Federated Orchestration Server coordinating weighted aggregation."""

    def __init__(self, initial_weights: np.ndarray) -> None:
        self.global_weights = initial_weights.copy().astype(np.float64)

    def aggregate(self, client_weights: List[np.ndarray], sample_counts: List[int]) -> np.ndarray:
        total_samples = sum(sample_counts)
        aggregated = np.zeros_like(self.global_weights)

        for w_k, n_k in zip(client_weights, sample_counts):
            weight_ratio = float(n_k) / total_samples
            aggregated += weight_ratio * w_k

        self.global_weights = aggregated
        return self.global_weights
