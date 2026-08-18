r"""
Spectral Graph Convolutional Networks (GCN - Kipf & Welling, 2017).

Layer Propagation Rule:
    H^{(l+1)} = \sigma\left( \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)} \right)
where \tilde{A} = A + I_N (added self-loops) and \tilde{D}_{ii} = \sum_j \tilde{A}_{ij}.
"""

from typing import List, Optional
import numpy as np


class GraphConvolutionLayer:
    """Spectral Graph Convolution Layer with normalized Laplacian message passing."""

    def __init__(self, in_features: int, out_features: int, seed: int = 42) -> None:
        rng = np.random.RandomState(seed)
        scale = np.sqrt(2.0 / (in_features + out_features))
        self.W = rng.normal(0, scale, size=(in_features, out_features))
        self.b = np.zeros(out_features)

    @staticmethod
    def normalize_adjacency(A: np.ndarray) -> np.ndarray:
        """Computes symmetric normalized adjacency \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}."""
        N = A.shape[0]
        A_tilde = A + np.eye(N)
        deg = np.sum(A_tilde, axis=1)
        deg_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        D_inv_sqrt = np.diag(deg_inv_sqrt)
        return D_inv_sqrt @ A_tilde @ D_inv_sqrt

    def forward(self, H: np.ndarray, A_norm: np.ndarray) -> np.ndarray:
        """
        H: (N, in_features)
        A_norm: (N, N)
        """
        support = H @ self.W
        out = A_norm @ support + self.b
        return out


class GCNNetwork:
    """Multi-layer Graph Convolutional Network."""

    def __init__(self, in_features: int, hidden_dim: int, num_classes: int, seed: int = 42) -> None:
        self.gcn1 = GraphConvolutionLayer(in_features, hidden_dim, seed=seed)
        self.gcn2 = GraphConvolutionLayer(hidden_dim, num_classes, seed=seed + 1)

    def forward(self, X: np.ndarray, A: np.ndarray) -> np.ndarray:
        A_norm = GraphConvolutionLayer.normalize_adjacency(A)
        h1 = np.maximum(self.gcn1.forward(X, A_norm), 0.0) # ReLU
        logits = self.gcn2.forward(h1, A_norm)
        return logits
