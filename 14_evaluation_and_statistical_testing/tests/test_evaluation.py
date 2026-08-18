r"""
Unit Tests for 14_evaluation_and_statistical_testing suite.
"""

import numpy as np
import pytest

from evaluation.hypothesis_testing import PermutationTest, KolmogorovSmirnov2Sample, BenjaminiHochbergCorrection
from evaluation.calibration_and_metrics import ClassificationMetricsEvaluator, ExpectedCalibrationError
from evaluation.cross_validation import PurgedGroupTimeSeriesSplit, StationaryBlockBootstrap


def test_hypothesis_testing():
    # Permutation test on distinct distributions
    sample_a = np.random.normal(loc=0.0, scale=1.0, size=50)
    sample_b = np.random.normal(loc=3.0, scale=1.0, size=50)

    diff, p_val = PermutationTest.test_difference(sample_a, sample_b, n_permutations=200, seed=42)
    assert diff > 2.0
    assert p_val < 0.01

    # KS test
    d_stat, p_ks = KolmogorovSmirnov2Sample.test(sample_a, sample_b)
    assert d_stat > 0.5
    assert p_ks < 0.01

    # Benjamini-Hochberg FDR correction
    raw_p = np.array([0.001, 0.005, 0.04, 0.20, 0.80])
    q_vals, sig = BenjaminiHochbergCorrection.adjust_pvalues(raw_p, fdr_threshold=0.05)
    assert q_vals[0] < 0.01
    assert not sig[-1]


def test_calibration_and_classification_metrics():
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0, 1, 0])
    y_scores = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.3, 0.85, 0.15, 0.6, 0.4])

    auc = ClassificationMetricsEvaluator.roc_auc_score(y_true, y_scores)
    assert auc >= 0.90

    brier = ClassificationMetricsEvaluator.brier_score(y_true, y_scores)
    assert brier < 0.15

    mcc = ClassificationMetricsEvaluator.matthews_corrcoef(y_true, (y_scores >= 0.5).astype(int))
    assert mcc >= 0.80

    # Expected Calibration Error
    ece_calc = ExpectedCalibrationError(n_bins=5)
    ece, _, _ = ece_calc.compute(y_true, y_scores)
    assert ece < 0.25


def test_purged_cv_and_block_bootstrap():
    n_samples = 100
    cv = PurgedGroupTimeSeriesSplit(n_splits=3, purge_window=4, embargo_pct=0.05)
    splits = list(cv.split(n_samples))
    assert len(splits) == 3

    for train_idx, test_idx in splits:
        assert len(train_idx) > 0
        assert len(test_idx) > 0
        # No intersection
        assert len(set(train_idx).intersection(set(test_idx))) == 0

    # Stationary Block Bootstrap
    sbb = StationaryBlockBootstrap(expected_block_length=5, seed=42)
    data = np.arange(50)
    bootstrapped = sbb.sample(data, sample_length=50)
    assert len(bootstrapped) == 50
