r"""
Variational Autoencoders (VAE) with Gaussian Reparameterization & ELBO Loss.

Formulations:
- Reparameterization Trick: z = \mu(x) + \sigma(x) \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
- Evidence Lower Bound (ELBO):
  \mathcal{L}(x; \theta, \phi) = \mathbb{E}_{q_\phi(z|x)} [ \log p_\theta(x|z) ] - D_{\text{KL}}( q_\phi(z|x) \| p(z) )
  D_{\text{KL}} = -\frac{1}{2} \sum_{j=1}^d [ 1 + \log(\sigma_j^2) - \mu_j^2 - \sigma_j^2 ]
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np


@dataclass
class VAEOutput:
    x_reconstructed: np.ndarray
    mu: np.ndarray
    log_var: np.ndarray
    z_sampled: np.ndarray
    elbo_loss: float
    recon_loss: float
    kl_loss: float


class VariationalAutoencoder:
    """Variational Autoencoder (Kingma & Welling, 2013)."""

    def __init__(self, input_dim: int, latent_dim: int, hidden_dim: int = 32, seed: int = 42) -> None:
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        rng = np.random.RandomState(seed)

        # Encoder: x -> hidden -> (mu, log_var)
        scale = np.sqrt(2.0 / input_dim)
        self.W_enc = rng.normal(0, scale, size=(input_dim, hidden_dim))
        self.b_enc = np.zeros(hidden_dim)

        scale_h = np.sqrt(2.0 / hidden_dim)
        self.W_mu = rng.normal(0, scale_h, size=(hidden_dim, latent_dim))
        self.b_mu = np.zeros(latent_dim)
        self.W_logvar = rng.normal(0, scale_h, size=(hidden_dim, latent_dim))
        self.b_logvar = np.zeros(latent_dim)

        # Decoder: z -> hidden -> x_hat
        scale_l = np.sqrt(2.0 / latent_dim)
        self.W_dec = rng.normal(0, scale_l, size=(latent_dim, hidden_dim))
        self.b_dec = np.zeros(hidden_dim)

        self.W_out = rng.normal(0, scale_h, size=(hidden_dim, input_dim))
        self.b_out = np.zeros(input_dim)

    def encode(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = np.tanh(x @ self.W_enc + self.b_enc)
        mu = h @ self.W_mu + self.b_mu
        log_var = h @ self.W_logvar + self.b_logvar
        return mu, log_var

    def reparameterize(self, mu: np.ndarray, log_var: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
        std = np.exp(0.5 * log_var)
        eps = rng.normal(0, 1, size=mu.shape)
        return mu + std * eps

    def decode(self, z: np.ndarray) -> np.ndarray:
        h = np.tanh(z @ self.W_dec + self.b_dec)
        return h @ self.W_out + self.b_out

    def forward(self, x: np.ndarray, seed: Optional[int] = None) -> VAEOutput:
        rng = np.random.RandomState(seed)
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var, rng)
        x_recon = self.decode(z)

        # 1. Reconstruction MSE Loss: 0.5 * ||x - x_recon||^2
        recon_loss = float(0.5 * np.mean(np.sum((x - x_recon) ** 2, axis=1)))

        # 2. Analytical KL Divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        kl_div = float(-0.5 * np.mean(np.sum(1.0 + log_var - mu ** 2 - np.exp(log_var), axis=1)))

        elbo = recon_loss + kl_div

        return VAEOutput(
            x_reconstructed=x_recon,
            mu=mu,
            log_var=log_var,
            z_sampled=z,
            elbo_loss=elbo,
            recon_loss=recon_loss,
            kl_loss=kl_div,
        )
