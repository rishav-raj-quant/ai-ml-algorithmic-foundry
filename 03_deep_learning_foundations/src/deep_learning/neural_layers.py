r"""
Vectorized Neural Network Layers & Losses: Dense, Conv2D (im2col), MaxPool, BatchNorm, LayerNorm.
"""

from typing import List, Optional, Tuple
import numpy as np
from .autograd_engine import Tensor


def im2col_indices(
    x: np.ndarray,
    filter_h: int,
    filter_w: int,
    padding: int = 1,
    stride: int = 1,
) -> np.ndarray:
    """
    Transforms 4D tensor (N, C, H, W) to 2D matrix for vectorized convolution.
    """
    N, C, H, W = x.shape
    out_h = int((H + 2 * padding - filter_h) / stride + 1)
    out_w = int((W + 2 * padding - filter_w) / stride + 1)

    x_padded = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant")

    # Generate sliding window indices
    i0 = np.repeat(np.arange(filter_h), filter_w)
    i0 = np.tile(i0, C)
    i1 = stride * np.repeat(np.arange(out_h), out_w)
    j0 = np.tile(np.arange(filter_w), filter_h * C)
    j1 = stride * np.tile(np.arange(out_w), out_h)

    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)
    k = np.repeat(np.arange(C), filter_h * filter_w).reshape(-1, 1)

    cols = x_padded[:, k, i, j]
    cols = cols.transpose(1, 2, 0).reshape(filter_h * filter_w * C, -1)
    return cols


class DenseLayer:
    """Fully Connected Dense Linear Layer: Y = X W + b."""

    def __init__(self, in_features: int, out_features: int, seed: int = 42) -> None:
        rng = np.random.RandomState(seed)
        # He / Kaiming Normal initialization
        w_init = rng.normal(0, np.sqrt(2.0 / in_features), size=(in_features, out_features))
        self.weight = Tensor(w_init, requires_grad=True)
        self.bias = Tensor(np.zeros(out_features), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias

    @property
    def parameters(self) -> List[Tensor]:
        return [self.weight, self.bias]


class Conv2DLayer:
    """Vectorized 2D Convolution Layer via im2col GEMM lowerings."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1, seed: int = 42) -> None:
        self.in_c = in_channels
        self.out_c = out_channels
        self.k = kernel_size
        self.stride = stride
        self.padding = padding

        rng = np.random.RandomState(seed)
        # Weight shape: (out_channels, in_channels, k, k)
        w_shape = (out_channels, in_channels, kernel_size, kernel_size)
        w_init = rng.normal(0, np.sqrt(2.0 / (in_channels * kernel_size * kernel_size)), size=w_shape)
        self.weight = w_init
        self.bias = np.zeros(out_channels)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass for 4D input (N, C, H, W)."""
        N, C, H, W = x.shape
        out_h = int((H + 2 * self.padding - self.k) / self.stride + 1)
        out_w = int((W + 2 * self.padding - self.k) / self.stride + 1)

        x_cols = im2col_indices(x, self.k, self.k, padding=self.padding, stride=self.stride)
        w_row = self.weight.reshape(self.out_c, -1)

        out = w_row @ x_cols + self.bias[:, None]
        out = out.reshape(self.out_c, out_h, out_w, N)
        out = out.transpose(3, 0, 1, 2)
        return out


class MaxPool2DLayer:
    """Vectorized 2D Spatial Max-Pooling Layer."""

    def __init__(self, pool_size: int = 2, stride: int = 2) -> None:
        self.p = pool_size
        self.stride = stride

    def forward(self, x: np.ndarray) -> np.ndarray:
        N, C, H, W = x.shape
        out_h = int((H - self.p) / self.stride + 1)
        out_w = int((W - self.p) / self.stride + 1)

        out = np.zeros((N, C, out_h, out_w))
        for i in range(out_h):
            for j in range(out_w):
                h_start = i * self.stride
                w_start = j * self.stride
                patch = x[:, :, h_start:h_start + self.p, w_start:w_start + self.p]
                out[:, :, i, j] = np.max(patch, axis=(2, 3))

        return out


class BatchNormalization:
    """Batch Normalization layer with running mean and variance tracking."""

    def __init__(self, num_features: int, momentum: float = 0.9, eps: float = 1e-5) -> None:
        self.gamma = np.ones(num_features)
        self.beta = np.zeros(num_features)
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.momentum = float(momentum)
        self.eps = float(eps)

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if training:
            mean = np.mean(x, axis=0)
            var = np.var(x, axis=0)
            self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * var
            x_hat = (x - mean) / np.sqrt(var + self.eps)
        else:
            x_hat = (x - self.running_mean) / np.sqrt(self.running_var + self.eps)

        return self.gamma * x_hat + self.beta


class LayerNormalization:
    """Layer Normalization across feature dimensions."""

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        self.gamma = np.ones(normalized_shape)
        self.beta = np.zeros(normalized_shape)
        self.eps = float(eps)

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        x_hat = (x - mean) / np.sqrt(var + self.eps)
        return self.gamma * x_hat + self.beta


class CrossEntropyLoss:
    """Numerically stable Softmax Cross-Entropy Loss."""

    @staticmethod
    def forward(logits: Tensor, targets: np.ndarray) -> Tensor:
        # Shift logits for numerical stability: max subtraction
        x_data = logits.data
        max_x = np.max(x_data, axis=-1, keepdims=True)
        exp_x = np.exp(x_data - max_x)
        probs = exp_x / np.sum(exp_x, axis=-1, keepdims=True)

        n = len(targets)
        # Negative log likelihood of true class
        log_probs = np.log(np.maximum(probs[np.arange(n), targets], 1e-12))
        loss_val = float(- np.mean(log_probs))

        out = Tensor(loss_val, requires_grad=logits.requires_grad, _children=(logits,), _op="cross_entropy")

        def _backward() -> None:
            if logits.requires_grad and logits.grad is not None:
                # Gradient w.r.t logits: 1/n * (p_k - 1_{k = y})
                d_logits = probs.copy()
                d_logits[np.arange(n), targets] -= 1.0
                d_logits /= n
                logits.grad += d_logits

        out._backward = _backward
        return out
