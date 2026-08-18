r"""
Denoising Diffusion Probabilistic Models (DDPM - Ho et al., 2020).

Forward Diffusion Process:
    q(x_t | x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t} x_0, (1 - \bar{\alpha}_t) I)
Reverse Denoising Step:
    x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t) \right) + \sigma_t z
"""

from typing import Optional, Tuple
import numpy as np


class GaussianDiffusionDDPM:
    """Discrete-time Denoising Diffusion Probabilistic Model."""

    def __init__(self, timesteps: int = 100, beta_start: float = 1e-4, beta_end: float = 0.02) -> None:
        self.T = int(timesteps)
        self.betas = np.linspace(beta_start, beta_end, timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])

        # Precompute constants for forward sampling
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)

        # Precompute variance for reverse step
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

    def q_sample(self, x_0: np.ndarray, t: np.ndarray, noise: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forward diffusion step: samples x_t from q(x_t | x_0) in closed form.
        """
        if noise is None:
            noise = np.random.normal(0, 1, size=x_0.shape)

        sqrt_alpha_bar = self.sqrt_alphas_cumprod[t][:, None]
        sqrt_one_minus_alpha_bar = self.sqrt_one_minus_alphas_cumprod[t][:, None]

        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise
        return x_t, noise

    def p_sample_step(
        self,
        denoise_fn,
        x_t: np.ndarray,
        t_idx: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Single reverse denoising step from t to t-1.
        """
        rng = np.random.RandomState(seed)
        beta_t = self.betas[t_idx]
        alpha_t = self.alphas[t_idx]
        alpha_bar_t = self.alphas_cumprod[t_idx]

        # Predict noise epsilon_theta(x_t, t)
        pred_noise = denoise_fn(x_t, t_idx)

        # Mean formula
        coef = beta_t / np.sqrt(1.0 - alpha_bar_t)
        mean = (1.0 / np.sqrt(alpha_t)) * (x_t - coef * pred_noise)

        if t_idx == 0:
            return mean
        else:
            sigma_t = np.sqrt(self.posterior_variance[t_idx])
            z = rng.normal(0, 1, size=x_t.shape)
            return mean + sigma_t * z

    def sample_loop(self, denoise_fn, shape: Tuple[int, ...], seed: Optional[int] = None) -> np.ndarray:
        """
        Generates samples from pure Gaussian noise x_T ~ N(0, I) via full reverse chain.
        """
        rng = np.random.RandomState(seed)
        x = rng.normal(0, 1, size=shape)

        for t in reversed(range(self.T)):
            x = self.p_sample_step(denoise_fn, x, t, seed=None)

        return x
