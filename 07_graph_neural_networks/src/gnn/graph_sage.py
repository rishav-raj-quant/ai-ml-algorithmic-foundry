r"""
GraphSAGE: Inductive Representation Learning on Large Graphs (Hamilton et al., 2017).

Neighborhood Aggregation:
    h_{\mathcal{N}(v)}^{(k)} = \text{AGGREGATE}_k\left( \{ h_u^{(k-1)}, \forall u \in \mathcal{N}(v) \} \right)
    h_v^{(k)} = \sigma\left( \mathbf{W}^{(k)} \cdot \left[ h_v^{(k-1)} \,\|\, h_{\mathcal{N}(v)}^{(k)} \right] \right)
"""

from typing import List, Optional
import numpy as np


class GraphSAGELayer:
    """Mean Aggregator GraphSAGE Layer with self-concatenation."""

    def __init__(self, in_features: int, out_features: int, seed: int = 42) -> None:
        rng = np.random.RandomState(seed)
        # Input to weight is concatenated [h_v || h_neigh] => 2 * in_features
        scale = np.sqrt(2.0 / (2 * in_features + out_features))
        self.W = rng.normal(0, scale, size=(2 * in_features, out_features))
        self.b = np.zeros(out_features)

    def forward(self, H: np.ndarray, A: np.ndarray) -> np.ndarray:
        """
        H: (N, in_features)
        A: (N, N) binary adjacency
        """
        N = H.shape[0]
        # Mean neighbor aggregation
        deg = np.sum(A, axis=1, keepdims=True)
        A_norm = A / np.maximum(deg, 1.0)
        h_neigh = A_norm @ H # (N, in_features)

        # Concatenate self and neighbor features: [H || h_neigh]
        h_concat = np.hstack([H, h_neigh]) # (N, 2 * in_features)
        out = h_concat @ self.W + self.b
        # L2 normalization
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12)


class GraphSAGENetwork:
    """Multi-layer GraphSAGE Network."""

    def __init__(self, in_features: int, hidden_dim: int, num_classes: int, seed: int = 42) -> None:
        self.sage1 = GraphSAGELayer(in_features, hidden_dim, seed=seed)
        self.sage2 = GraphSAGELayer(hidden_dim, num_classes, seed=seed + 1)

    def forward(self, X: np.ndarray, A: np.ndarray) -> np.ndarray:
        h1 = np.maximum(self.sage1.forward(X, A), 0.0)
        out = self.sage2.forward(h1, A)
        return out
