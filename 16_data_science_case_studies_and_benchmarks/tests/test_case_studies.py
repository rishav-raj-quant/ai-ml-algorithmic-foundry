r"""
Unit Tests for 16_data_science_case_studies_and_benchmarks suite.
"""

import numpy as np
import pytest

from case_studies.financial_microstructure import OrderBookMicrostructure, VolumeSynchronizedToxicityVPIN
from case_studies.recommendation_systems import MatrixFactorizationALS, TwoTowerVectorRetrieval
from case_studies.biomedical_survival import CoxProportionalHazards


def test_financial_microstructure_and_vpin():
    bids = np.array([[100.0, 100.0], [100.0, 100.0]])
    asks = np.array([[50.0, 50.0], [150.0, 150.0]])
    obi = OrderBookMicrostructure.compute_order_book_imbalance(bids, asks)
    assert obi[0] > 0.0 # Positive bid pressure
    assert obi[1] < 0.0 # Positive ask pressure

    # VPIN calculation
    trade_prices = np.array([100.0, 100.5, 101.0, 100.8, 101.2, 101.5] * 20)
    trade_vols = np.full(len(trade_prices), 200.0)
    vpin_calc = VolumeSynchronizedToxicityVPIN(bar_volume=400.0, window_bars=5)
    vpin = vpin_calc.calculate_vpin(trade_prices, trade_vols)
    assert len(vpin) > 0
    assert (vpin >= 0.0).all() and (vpin <= 1.0).all()


def test_recommendation_systems():
    # User-item interaction matrix (4 users, 5 items)
    R = np.array([
        [5, 3, 0, 0, 1],
        [4, 0, 0, 1, 2],
        [1, 1, 0, 5, 4],
        [0, 0, 5, 4, 0],
    ], dtype=float)

    als = MatrixFactorizationALS(n_factors=4, n_iter=10, seed=42).fit(R)
    scores_u0 = als.predict_user_scores(user_id=0)
    assert len(scores_u0) == 5

    # Two-Tower Candidate Retrieval
    user_feats = np.random.normal(0, 1, size=(3, 8))
    item_feats = np.random.normal(0, 1, size=(10, 6))

    two_tower = TwoTowerVectorRetrieval(user_dim=8, item_dim=6, embedding_dim=4, seed=42)
    top_indices, top_scores = two_tower.retrieve_top_k(user_feats, item_feats, top_k=3)
    assert top_indices.shape == (3, 3)
    assert top_scores.shape == (3, 3)


def test_cox_proportional_hazards():
    rng = np.random.RandomState(42)
    N = 80
    # True beta = [1.5, -0.8]
    X = rng.normal(0, 1, size=(N, 2))
    # Simulated exponential survival time: T ~ Exp(lambda_0 * exp(X beta))
    true_beta = np.array([1.5, -0.8])
    hazard_ratio = np.exp(X @ true_beta)
    durations = rng.exponential(1.0 / (hazard_ratio + 1e-4))
    events = (durations < 2.0).astype(int) # Right-censoring at t=2.0
    durations = np.minimum(durations, 2.0)

    cox = CoxProportionalHazards(max_iter=30).fit(X, durations, events)
    assert len(cox.coef_) == 2
    # Signs of estimated coefficients should match true hazard influences
    assert cox.coef_[0] > 0.0
    assert cox.coef_[1] < 0.0
