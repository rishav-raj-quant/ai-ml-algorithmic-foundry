r"""
Unit Tests for 13_data_engineering_and_feature_store suite.
"""

import numpy as np
import pytest

from data_engineering.streaming_sketches import CountMinSketch, HyperLogLog, ReservoirSampler
from data_engineering.feature_engineering import OutOfFoldTargetEncoder, WeightOfEvidenceEncoder, MultivariateImputerMICE
from data_engineering.anomaly_detection import IsolationForestDetector, LocalOutlierFactorDetector


def test_count_min_sketch_and_hyperloglog():
    cms = CountMinSketch(width=500, depth=4, seed=42)
    for _ in range(50):
        cms.add("user_alice")
    for _ in range(20):
        cms.add("user_bob")

    assert cms.estimate("user_alice") >= 50
    assert cms.estimate("user_bob") >= 20
    assert cms.estimate("user_unknown") <= 5

    # HyperLogLog cardinality
    hll = HyperLogLog(precision_bits=8)
    for i in range(1000):
        hll.add(f"item_{i}")
    card_est = hll.count()
    # Relative error should be within ~10%
    assert abs(card_est - 1000) / 1000 < 0.12


def test_reservoir_sampler():
    sampler = ReservoirSampler(capacity=10, seed=42)
    for i in range(100):
        sampler.feed(i)
    sample = sampler.get_sample()
    assert len(sample) == 10


def test_target_encoder_and_woe():
    cats = np.array(["A", "A", "B", "B", "A", "B", "C", "C"])
    y = np.array([1, 1, 0, 0, 1, 0, 1, 0])

    encoder = OutOfFoldTargetEncoder(n_splits=2, smoothing=1.0)
    encoded = encoder.fit_transform(cats, y)
    assert len(encoded) == 8
    assert not np.isnan(encoded).any()

    # WoE
    woe = WeightOfEvidenceEncoder()
    woe_vals = woe.fit_transform(cats, y)
    assert len(woe_vals) == 8
    assert woe.information_value_ > 0.0


def test_mice_multivariate_imputer():
    rng = np.random.RandomState(42)
    X = rng.normal(0, 1, size=(50, 3))
    # Inject missing values
    X_nan = X.copy()
    X_nan[5, 0] = np.nan
    X_nan[10, 2] = np.nan

    imputer = MultivariateImputerMICE(max_iter=5)
    X_imputed = imputer.fit_transform(X_nan)
    assert not np.isnan(X_imputed).any()


def test_isolation_forest_and_lof():
    rng = np.random.RandomState(42)
    # 50 inliers ~ N(0, 1) + 2 extreme outliers at [10, 10]
    inliers = rng.normal(0, 1, size=(50, 2))
    outliers = np.array([[10.0, 10.0], [-10.0, -10.0]])
    X = np.vstack([inliers, outliers])

    iforest = IsolationForestDetector(n_estimators=30, seed=42).fit(X)
    scores = iforest.score_samples(X)
    # Outliers should have higher anomaly score than average inliers
    assert scores[-1] > np.mean(scores[:-2])

    lof = LocalOutlierFactorDetector(n_neighbors=5)
    lof_scores = lof.fit_predict_scores(X)
    assert lof_scores[-1] > np.mean(lof_scores[:-2])
