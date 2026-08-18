r"""
Biological Learning Rules: Spike-Timing-Dependent Plasticity (STDP) & BCM Theory.

Formulations:
- Pairwise Asymmetric STDP:
    \Delta W = \begin{cases} A_+ \exp\left(-\frac{\Delta t}{\tau_+}\right) & \text{if } \Delta t > 0 \text{ (causal: pre before post)} \\ - A_- \exp\left(\frac{\Delta t}{\tau_-}\right) & \text{if } \Delta t < 0 \text{ (anti-causal: post before pre)} \end{cases}
- BCM Theory (Bienenstock-Cooper-Munro):
    \frac{dw_j}{dt} = \eta y (y - \theta_M) x_j, \quad \theta_M = \mathbb{E}[y^2]
"""

from typing import Optional, Tuple
import numpy as np


class SpikeTimingDependentPlasticity:
    """Asymmetric Exponential STDP Synaptic Weight Update."""

    def __init__(self, A_plus: float = 0.01, A_minus: float = 0.012, tau_plus: float = 20.0, tau_minus: float = 20.0, w_min: float = 0.0, w_max: float = 1.0) -> None:
        self.A_p = float(A_plus)
        self.A_m = float(A_minus)
        self.tau_p = float(tau_plus)
        self.tau_m = float(tau_minus)
        self.w_min = float(w_min)
        self.w_max = float(w_max)

    def compute_weight_change(self, t_pre: float, t_post: float) -> float:
        """
        Delta t = t_post - t_pre
        """
        dt = t_post - t_pre
        if dt > 0:
            # Long-Term Potentiation (LTP)
            dw = self.A_p * np.exp(- dt / self.tau_p)
        elif dt < 0:
            # Long-Term Depression (LTD)
            dw = - self.A_m * np.exp(dt / self.tau_m)
        else:
            dw = 0.0
        return float(dw)

    def update_weight(self, current_weight: float, t_pre: float, t_post: float) -> float:
        dw = self.compute_weight_change(t_pre, t_post)
        return float(np.clip(current_weight + dw, self.w_min, self.w_max))


class BCMSynapticPlasticity:
    """Bienenstock-Cooper-Munro (BCM) Synaptic Plasticity with dynamic sliding modification threshold."""

    def __init__(self, lr: float = 0.01, tau_theta: float = 50.0) -> None:
        self.lr = float(lr)
        self.tau_theta = float(tau_theta)
        self.theta = 0.5 # Sliding threshold

    def step(self, w: np.ndarray, x: np.ndarray) -> np.ndarray:
        """
        Executes single BCM update step: dw = lr * y * (y - theta) * x
        """
        y = float(np.dot(w, x))
        # BCM update
        dw = self.lr * y * (y - self.theta) * x
        w_new = w + dw
        # Update sliding modification threshold: theta ~ E[y^2]
        self.theta += (y ** 2 - self.theta) / self.tau_theta
        return w_new
