r"""
Unit Tests for 07_graph_neural_networks suite.
"""

import numpy as np
import pytest

from gnn.graph_convolution import GraphConvolutionLayer, GCNNetwork
from gnn.graph_attention import GraphAttentionLayer, GATNetwork
from gnn.graph_sage import GraphSAGELayer, GraphSAGENetwork


def test_gcn_propagation():
    N, d_in, d_out = 6, 8, 4
    X = np.random.normal(0, 1, size=(N, d_in))
    # Undirected adjacency
    A = np.array([
        [0, 1, 1, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [1, 1, 0, 1, 0, 0],
        [0, 0, 1, 0, 1, 1],
        [0, 0, 0, 1, 0, 1],
        [0, 0, 0, 1, 1, 0],
    ])

    gcn = GCNNetwork(in_features=d_in, hidden_dim=16, num_classes=d_out, seed=42)
    logits = gcn.forward(X, A)
    assert logits.shape == (N, d_out)


def test_gat_propagation():
    N, d_in, d_out = 5, 6, 3
    X = np.random.normal(0, 1, size=(N, d_in))
    A = np.ones((N, N)) - np.eye(N) # Fully connected

    gat = GATNetwork(in_features=d_in, hidden_dim=8, num_classes=d_out, seed=42)
    out = gat.forward(X, A)
    assert out.shape == (N, d_out)


def test_graphsage_propagation():
    N, d_in, d_out = 6, 8, 2
    X = np.random.normal(0, 1, size=(N, d_in))
    A = np.eye(N)

    sage = GraphSAGENetwork(in_features=d_in, hidden_dim=12, num_classes=d_out, seed=42)
    out = sage.forward(X, A)
    assert out.shape == (N, d_out)
