r"""
First-Principles Optimizers: AdamW, SGD with Nesterov Momentum, RMSprop & Lion.
"""

from typing import List
import numpy as np
from .autograd_engine import Tensor


class AdamW:
    r"""
    Decoupled Weight Decay AdamW Optimizer (Loshchilov & Hutter, 2019).
    
    m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
    v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
    \theta_t = \theta_{t-1} - \eta_t ( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1} )
    """

    def __init__(
        self,
        parameters: List[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.params = parameters
        self.lr = float(lr)
        self.beta1, self.beta2 = betas
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.t = 0

        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            g = p.grad
            # First and second moment estimates
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g ** 2)

            # Bias correction
            m_hat = self.m[i] / (1.0 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.beta2 ** self.t)

            # Parameter update with decoupled weight decay
            update = m_hat / (np.sqrt(v_hat) + self.eps) + self.weight_decay * p.data
            p.data -= self.lr * update

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


class SGDMomentum:
    """Stochastic Gradient Descent with Nesterov Accelerated Momentum (NAG)."""

    def __init__(self, parameters: List[Tensor], lr: float = 0.01, momentum: float = 0.9, nesterov: bool = True) -> None:
        self.params = parameters
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.nesterov = nesterov
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            self.v[i] = self.momentum * self.v[i] + g
            if self.nesterov:
                update = self.momentum * self.v[i] + g
            else:
                update = self.v[i]
            p.data -= self.lr * update

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


class RMSprop:
    """RMSprop optimizer with exponential moving average variance."""

    def __init__(self, parameters: List[Tensor], lr: float = 0.01, alpha: float = 0.99, eps: float = 1e-8) -> None:
        self.params = parameters
        self.lr = float(lr)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            self.v[i] = self.alpha * self.v[i] + (1.0 - self.alpha) * (g ** 2)
            p.data -= self.lr * g / (np.sqrt(self.v[i]) + self.eps)

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()


class LionOptimizer:
    r"""
    EvoLved Sign Momentum (Lion) Optimizer (Chen et al., Google Brain 2023).
    
    c_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t
    \theta_t = \theta_{t-1} - \eta_t ( \text{sign}(c_t) + \lambda \theta_{t-1} )
    m_t = \beta_2 m_{t-1} + (1 - \beta_2) g_t
    """

    def __init__(self, parameters: List[Tensor], lr: float = 1e-4, betas: tuple[float, float] = (0.9, 0.99), weight_decay: float = 0.01) -> None:
        self.params = parameters
        self.lr = float(lr)
        self.beta1, self.beta2 = betas
        self.weight_decay = float(weight_decay)
        self.m = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            c_t = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            update = np.sign(c_t) + self.weight_decay * p.data
            p.data -= self.lr * update
            self.m[i] = self.beta2 * self.m[i] + (1.0 - self.beta2) * g

    def zero_grad(self) -> None:
        for p in self.params:
            p.zero_grad()
