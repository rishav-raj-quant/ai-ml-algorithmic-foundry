r"""
Unit Tests for 03_deep_learning_foundations suite.
"""

import numpy as np
import pytest

from deep_learning.autograd_engine import Tensor
from deep_learning.neural_layers import DenseLayer, Conv2DLayer, MaxPool2DLayer, BatchNormalization, LayerNormalization, CrossEntropyLoss
from deep_learning.optimizers import AdamW, SGDMomentum, LionOptimizer
from deep_learning.recurrent_networks import LSTMCell, GRUCell


def test_autograd_graph_and_backprop():
    x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]), requires_grad=True)
    W = Tensor(np.array([[0.5, -0.5], [1.0, 0.0]]), requires_grad=True)
    b = Tensor(np.array([0.1, -0.1]), requires_grad=True)

    # Dynamic graph: y = relu(x @ W + b).sum()
    h = x @ W + b
    y = h.relu().sum()
    y.backward()

    assert x.grad is not None
    assert W.grad is not None
    assert b.grad is not None
    assert x.grad.shape == (2, 2)
    assert W.grad.shape == (2, 2)
    assert b.grad.shape == (2,)


def test_neural_dense_and_cross_entropy():
    dense = DenseLayer(in_features=4, out_features=3, seed=42)
    x = Tensor(np.random.normal(0, 1, size=(5, 4)), requires_grad=False)
    targets = np.array([0, 2, 1, 0, 2])

    logits = dense(x)
    loss = CrossEntropyLoss.forward(logits, targets)
    loss.backward()

    assert dense.weight.grad is not None
    assert dense.bias.grad is not None
    assert dense.weight.grad.shape == (4, 3)


def test_conv2d_and_maxpool_layers():
    conv = Conv2DLayer(in_channels=3, out_channels=8, kernel_size=3, padding=1, stride=1)
    x = np.random.normal(0, 1, size=(2, 3, 16, 16))
    out_conv = conv.forward(x)
    assert out_conv.shape == (2, 8, 16, 16)

    pool = MaxPool2DLayer(pool_size=2, stride=2)
    out_pool = pool.forward(out_conv)
    assert out_pool.shape == (2, 8, 8, 8)


def test_normalization_layers():
    x = np.random.normal(loc=5.0, scale=2.0, size=(10, 16))
    bn = BatchNormalization(num_features=16)
    out_bn = bn.forward(x, training=True)
    assert np.allclose(np.mean(out_bn, axis=0), 0.0, atol=1e-5)
    assert np.allclose(np.var(out_bn, axis=0), 1.0, atol=1e-3)

    ln = LayerNormalization(normalized_shape=16)
    out_ln = ln.forward(x)
    assert np.allclose(np.mean(out_ln, axis=-1), 0.0, atol=1e-5)
    assert np.allclose(np.var(out_ln, axis=-1), 1.0, atol=1e-3)


def test_recurrent_cells():
    lstm = LSTMCell(input_size=8, hidden_size=16)
    x_t = np.random.normal(0, 1, size=(4, 8))
    h0 = np.zeros((4, 16))
    c0 = np.zeros((4, 16))
    h1, c1 = lstm.step(x_t, h0, c0)
    assert h1.shape == (4, 16)
    assert c1.shape == (4, 16)

    gru = GRUCell(input_size=8, hidden_size=16)
    h_gru = gru.step(x_t, h0)
    assert h_gru.shape == (4, 16)
