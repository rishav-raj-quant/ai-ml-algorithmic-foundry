r"""
Unit Tests for 06_probabilistic_generative_models suite.
"""

import numpy as np
import pytest

from generative_models.hidden_markov_model import HiddenMarkovModel
from generative_models.variational_autoencoder import VariationalAutoencoder
from generative_models.diffusion_models import GaussianDiffusionDDPM


def test_hidden_markov_model():
    hmm = HiddenMarkovModel(n_states=2, n_emissions=3, seed=42)
    obs = np.array([0, 1, 2, 0, 1])

    alpha, log_prob = hmm.forward(obs)
    assert alpha.shape == (5, 2)
    assert isinstance(log_prob, float)

    path, score = hmm.viterbi(obs)
    assert len(path) == 5
    assert all(p in (0, 1) for p in path)

    # Baum-Welch training
    hmm.fit_baum_welch(obs, max_iter=5)
    assert np.allclose(np.sum(hmm.A, axis=1), 1.0)


def test_variational_autoencoder():
    vae = VariationalAutoencoder(input_dim=8, latent_dim=2, hidden_dim=16, seed=42)
    x = np.random.normal(0, 1, size=(10, 8))

    out = vae.forward(x, seed=42)
    assert out.x_reconstructed.shape == (10, 8)
    assert out.mu.shape == (10, 2)
    assert out.elbo_loss >= 0.0
    assert out.kl_loss >= 0.0


def test_gaussian_diffusion_ddpm():
    ddpm = GaussianDiffusionDDPM(timesteps=20)
    x_0 = np.random.normal(0, 1, size=(5, 4))
    t = np.array([0, 5, 10, 15, 19])

    x_t, noise = ddpm.q_sample(x_0, t)
    assert x_t.shape == (5, 4)
    assert noise.shape == (5, 4)

    # Test reverse sample loop with dummy denoiser
    dummy_denoise = lambda x, t: np.zeros_like(x)
    samples = ddpm.sample_loop(dummy_denoise, shape=(4, 4), seed=42)
    assert samples.shape == (4, 4)
