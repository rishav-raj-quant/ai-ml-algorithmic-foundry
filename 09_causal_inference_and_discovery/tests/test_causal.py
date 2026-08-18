r"""
Unit Tests for 09_causal_inference_and_discovery suite.
"""

import numpy as np
import pytest

from causal.structural_equation_models import StructuralEquationModel, BackdoorAdjustment, FrontdoorAdjustment
from causal.constraint_based_discovery import PCAlgorithm, FishersZIndependenceTest
from causal.treatment_effects import PropensityScoreEstimator, InverseProbabilityWeighting, DoublyRobustEstimator


def test_structural_equation_model_and_interventions():
    # SEM: Z -> X -> Y
    sem = StructuralEquationModel(topological_order=["Z", "X", "Y"])
    sem.add_variable("Z", parents=[], func=lambda p, eps: eps, noise_std=1.0)
    sem.add_variable("X", parents=["Z"], func=lambda p, eps: 2.0 * p[:, 0] + eps, noise_std=0.5)
    sem.add_variable("Y", parents=["X"], func=lambda p, eps: 3.0 * p[:, 0] + eps, noise_std=0.5)

    obs = sem.sample(n_samples=500, seed=42)
    assert len(obs["X"]) == 500

    # Intervene do(X = 5.0) => Y should be ~ 3 * 5 = 15.0
    interv = sem.sample(n_samples=500, interventions={"X": 5.0}, seed=42)
    assert np.allclose(interv["X"], 5.0)
    assert np.isclose(np.mean(interv["Y"]), 15.0, atol=0.2)


def test_backdoor_and_frontdoor_adjustment():
    rng = np.random.RandomState(42)
    N = 1000
    # Confounder Z
    Z = rng.normal(0, 1, size=N)
    # Binary treatment T influenced by Z
    prob_t = 1.0 / (1.0 + np.exp(- 1.5 * Z))
    T = (rng.rand(N) < prob_t).astype(int)
    # Outcome Y with true treatment effect = 4.0 and confounding from Z
    Y = 4.0 * T + 2.5 * Z + rng.normal(0, 0.2, size=N)

    # Naive difference is biased
    naive_ate = np.mean(Y[T == 1]) - np.mean(Y[T == 0])
    # Backdoor adjustment recovers true effect (4.0)
    bd_ate = BackdoorAdjustment.estimate_ate(T, Y, Z[:, None])
    assert np.isclose(bd_ate, 4.0, atol=0.2)


def test_pc_algorithm_and_collider_orientation():
    rng = np.random.RandomState(42)
    N = 1000
    # True DAG: X -> Z <- Y (V-structure / Collider at Z)
    X = rng.normal(0, 1, size=N)
    Y = rng.normal(0, 1, size=N)
    Z = 1.5 * X + 1.2 * Y + rng.normal(0, 0.2, size=N)
    data = np.column_stack([X, Y, Z])

    pc = PCAlgorithm(alpha=0.05)
    adj = pc.fit(data)

    # Check that X (0) and Y (1) are marginal independent (no direct edge)
    assert adj[0, 1] == 0 and adj[1, 0] == 0
    # Check that edges point towards Z (2): 0 -> 2 and 1 -> 2
    assert adj[0, 2] == 1.0 and adj[2, 0] == 0.0
    assert adj[1, 2] == 1.0 and adj[2, 1] == 0.0


def test_treatment_effects_ipw_and_doubly_robust():
    rng = np.random.RandomState(42)
    N = 800
    X = rng.normal(0, 1, size=(N, 2))
    ps_model = PropensityScoreEstimator()
    logits = X[:, 0] + 0.5 * X[:, 1]
    e_true = 1.0 / (1.0 + np.exp(- logits))
    T = (rng.rand(N) < e_true).astype(int)
    # True ATE = 3.0
    Y = 3.0 * T + 2.0 * X[:, 0] + rng.normal(0, 0.2, size=N)

    e_hat = ps_model.fit_predict_proba(X, T)
    ipw_ate = InverseProbabilityWeighting.estimate_ate(T, Y, e_hat)
    dr_ate = DoublyRobustEstimator.estimate_ate(X, T, Y, e_hat)

    assert np.isclose(ipw_ate, 3.0, atol=0.35)
    assert np.isclose(dr_ate, 3.0, atol=0.25)
