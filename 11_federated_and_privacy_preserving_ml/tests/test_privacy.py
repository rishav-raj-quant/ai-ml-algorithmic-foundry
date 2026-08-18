r"""
Unit Tests for 11_federated_and_privacy_preserving_ml suite.
"""

import numpy as np
import pytest

from privacy.differential_privacy import LaplaceMechanism, GaussianMechanism, DPSGDClipAndPerturb
from privacy.federated_averaging import FederatedServer, FederatedClientFedAvg, FederatedClientFedProx
from privacy.secure_aggregation import ShamirSecretSharing, PairwiseMaskedSecureAggregator


def test_differential_privacy_mechanisms():
    val = np.array([10.0, -5.0])
    lap = LaplaceMechanism(epsilon=1.0, sensitivity=1.0)
    pert_lap = lap.perturb(val, seed=42)
    assert pert_lap.shape == (2,)

    gauss = GaussianMechanism(epsilon=1.0, delta=1e-4, l2_sensitivity=1.0)
    pert_gauss = gauss.perturb(val, seed=42)
    assert pert_gauss.shape == (2,)

    dp_sgd = DPSGDClipAndPerturb(clip_norm=1.0, noise_multiplier=0.5)
    grads = np.random.normal(0, 5, size=(16, 8)) # Unbounded gradients
    priv_grad = dp_sgd.process_gradients(grads, seed=42)
    assert priv_grad.shape == (8,)


def test_federated_averaging_and_prox():
    rng = np.random.RandomState(42)
    w_true = np.array([2.0, -1.0])

    # Client 1
    X1 = rng.normal(0, 1, size=(20, 2))
    y1 = X1 @ w_true
    c1 = FederatedClientFedAvg(client_id=0, X=X1, y=y1, lr=0.1)

    # Client 2
    X2 = rng.normal(0, 1, size=(30, 2))
    y2 = X2 @ w_true
    c2 = FederatedClientFedProx(client_id=1, X=X2, y=y2, lr=0.1, mu=0.05)

    server = FederatedServer(initial_weights=np.zeros(2))

    for _ in range(15):
        w1 = c1.local_train(server.global_weights, epochs=5)
        w2 = c2.local_train(server.global_weights, epochs=5)
        server.aggregate([w1, w2], [c1.n_samples, c2.n_samples])

    assert np.allclose(server.global_weights, w_true, atol=0.15)


def test_shamir_secret_sharing_and_masked_aggregation():
    sss = ShamirSecretSharing(prime=104729)
    secret = 42000
    shares = sss.generate_shares(secret=secret, k=3, n=5, seed=42)
    assert len(shares) == 5

    # Any 3 shares reconstruct secret
    recon_3 = sss.reconstruct_secret(shares[:3])
    assert recon_3 == secret

    # Any other combination of 3 shares
    recon_alt = sss.reconstruct_secret([shares[0], shares[2], shares[4]])
    assert recon_alt == secret

    # Pairwise masked secure aggregation
    sec_agg = PairwiseMaskedSecureAggregator(num_clients=3, vector_dim=4, seed=42)
    x0 = np.array([1.0, 2.0, 3.0, 4.0])
    x1 = np.array([10.0, 20.0, 30.0, 40.0])
    x2 = np.array([100.0, 200.0, 300.0, 400.0])
    true_sum = x0 + x1 + x2

    m0 = sec_agg.mask_client_vector(0, x0)
    m1 = sec_agg.mask_client_vector(1, x1)
    m2 = sec_agg.mask_client_vector(2, x2)

    # Masked individual vectors look random
    assert not np.allclose(m0, x0)

    # Aggregation cancels all masks
    agg_result = sec_agg.aggregate_masked_vectors([m0, m1, m2])
    assert np.allclose(agg_result, true_sum)
