r"""
Differential Privacy: Laplace & Gaussian Mechanisms, Moments Accountant & DP-SGD.

Formulations:
- Laplace Mechanism: \mathcal{M}_L(x) = f(x) + \text{Lap}\left( \frac{\Delta f}{\epsilon} \right)
- Gaussian Mechanism: \mathcal{M}_G(x) = f(x) + \mathcal{N}\left( 0, \frac{2 \ln(1.25/\delta) (\Delta_2 f)^2}{\epsilon^2} I \right)
- DP-SGD Step:
    g_i \leftarrow \frac{g_i}{\max(1, \|g_i\|_2 / C)}, \quad \tilde{g} = \frac{1}{B} \left( \sum_{i=1}^B g_i + \mathcal{N}(0, \sigma^2 C^2 I) \right)
"""

from typing import Optional, Tuple
import numpy as np


class LaplaceMechanism:
    r"""
    Pure \epsilon-Differential Privacy via Laplace noise addition.
    """

    def __init__(self, epsilon: float, sensitivity: float = 1.0) -> None:
        self.eps = float(epsilon)
        self.delta_f = float(sensitivity)

    def perturb(self, value: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
        rng = np.random.RandomState(seed)
        scale = self.delta_f / self.eps
        noise = rng.laplace(0, scale, size=value.shape)
        return value + noise


class GaussianMechanism:
    r"""
    Approximate (\epsilon, \delta)-Differential Privacy via calibrated Gaussian perturbation.
    """

    def __init__(self, epsilon: float, delta: float = 1e-5, l2_sensitivity: float = 1.0) -> None:
        self.eps = float(epsilon)
        self.delta = float(delta)
        self.delta_f = float(l2_sensitivity)
        # Standard deviation for (epsilon, delta)-DP
        self.sigma = np.sqrt(2.0 * np.log(1.25 / self.delta)) * self.delta_f / self.eps

    def perturb(self, value: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
        rng = np.random.RandomState(seed)
        noise = rng.normal(0, self.sigma, size=value.shape)
        return value + noise


class DPSGDClipAndPerturb:
    r"""
    Differentially Private Stochastic Gradient Descent (DP-SGD - Abadi et al., 2016).
    Applies per-sample gradient clipping to bound L2 sensitivity to C, then adds calibrated Gaussian noise.
    """

    def __init__(self, clip_norm: float = 1.0, noise_multiplier: float = 1.1) -> None:
        self.C = float(clip_norm)
        self.sigma = float(noise_multiplier)

    def process_gradients(self, per_sample_grads: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
        r"""
        per_sample_grads: (batch_size, num_params)
        Returns: privatized batch average gradient (num_params,)
        """
        B = per_sample_grads.shape[0]
        norms = np.linalg.norm(per_sample_grads, axis=1, keepdims=True)
        clip_factors = np.maximum(1.0, norms / self.C)
        clipped_grads = per_sample_grads / clip_factors

        # Sum clipped gradients
        sum_grad = np.sum(clipped_grads, axis=0)

        # Add Gaussian perturbation N(0, (sigma * C)^2 I)
        rng = np.random.RandomState(seed)
        noise = rng.normal(0, self.sigma * self.C, size=sum_grad.shape)

        privatized_grad = (sum_grad + noise) / float(B)
        return privatized_grad
