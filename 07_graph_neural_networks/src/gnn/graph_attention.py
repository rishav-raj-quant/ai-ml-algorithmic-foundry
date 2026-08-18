r"""
Graph Attention Networks (GAT - Veličković et al., 2018).

Attention Mechanism:
    \alpha_{ij} = \frac{\exp\left( \text{LeakyReLU}\left( \mathbf{a}^T [\mathbf{W} h_i \,\|\, \mathbf{W} h_j] \right) \right)}{\sum_{k \in \mathcal{N}_i} \exp\left( \text{LeakyReLU}\left( \mathbf{a}^T [\mathbf{W} h_i \,\|\, \mathbf{W} h_k] \right) \right)}
"""

from typing import Optional
import numpy as np


class GraphAttentionLayer:
    """Graph Attention Layer with LeakyReLU masked self-attention over adjacency."""

    def __init__(self, in_features: int, out_features: int, alpha_leaky: float = 0.2, seed: int = 42) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.alpha_leaky = float(alpha_leaky)
        rng = np.random.RandomState(seed)

        scale = np.sqrt(2.0 / (in_features + out_features))
        self.W = rng.normal(0, scale, size=(in_features, out_features))
        # Attention vector a \in R^{2 * out_features}
        self.a = rng.normal(0, scale, size=(2 * out_features,))

    def forward(self, H: np.ndarray, A: np.ndarray) -> np.ndarray:
        """
        H: (N, in_features)
        A: (N, N) binary adjacency with self-loops
        """
        N = H.shape[0]
        Wh = H @ self.W # (N, out_features)

        # Compute all pairwise concatenated logits e_{ij} = a^T [Wh_i || Wh_j]
        # a = [a_src, a_dst]
        a_src = self.a[:self.out_features]
        a_dst = self.a[self.out_features:]

        f_src = Wh @ a_src # (N,)
        f_dst = Wh @ a_dst # (N,)
        e = f_src[:, None] + f_dst[None, :] # (N, N)

        # LeakyReLU: max(x, alpha * x)
        e = np.where(e > 0, e, self.alpha_leaky * e)

        # Mask non-neighbors with -inf
        A_with_self = A + np.eye(N)
        e_masked = np.where(A_with_self > 0, e, -1e9)

        # Softmax per row
        max_e = np.max(e_masked, axis=1, keepdims=True)
        exp_e = np.exp(e_masked - max_e)
        attn_coeffs = exp_e / (np.sum(exp_e, axis=1, keepdims=True) + 1e-12)

        # Aggregation: h_i' = sum_j alpha_{ij} Wh_j
        out = attn_coeffs @ Wh
        return out


class GATNetwork:
    """Two-layer Graph Attention Network."""

    def __init__(self, in_features: int, hidden_dim: int, num_classes: int, seed: int = 42) -> None:
        self.gat1 = GraphAttentionLayer(in_features, hidden_dim, seed=seed)
        self.gat2 = GraphAttentionLayer(hidden_dim, num_classes, seed=seed + 1)

    def forward(self, X: np.ndarray, A: np.ndarray) -> np.ndarray:
        h1 = np.maximum(self.gat1.forward(X, A), 0.0) # ELU / ReLU
        out = self.gat2.forward(h1, A)
        return out
