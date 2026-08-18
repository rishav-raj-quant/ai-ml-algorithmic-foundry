r"""
Unit Tests for 15_mlops_and_system_design suite.
"""

import numpy as np
import pytest

from mlops.drift_monitoring import PopulationStabilityIndex, WassersteinDriftDetector, CUSUMDriftDetector
from mlops.compression_and_quantization import Int8Quantizer, MagnitudePruner, KnowledgeDistillationLoss


def test_drift_monitoring_metrics():
    # Stable samples (no drift)
    base = np.random.normal(0, 1, size=200)
    current_stable = np.random.normal(0, 1, size=200)
    current_drift = np.random.normal(3, 1, size=200)

    psi_calc = PopulationStabilityIndex(n_bins=10)
    psi_stable = psi_calc.calculate_psi(base, current_stable)
    psi_drift = psi_calc.calculate_psi(base, current_drift)

    assert psi_stable < 0.15
    assert psi_drift > 0.50

    # Wasserstein Distance
    w_dist_stable = WassersteinDriftDetector.compute_distance(base, current_stable)
    w_dist_drift = WassersteinDriftDetector.compute_distance(base, current_drift)
    assert w_dist_drift > w_dist_stable

    # CUSUM detector
    cusum = CUSUMDriftDetector(target_mean=0.0, threshold=4.0)
    drifted = False
    for _ in range(10):
        drifted, _, _ = cusum.update(value=2.0)
    assert drifted


def test_int8_quantization_and_dequantization():
    weights = np.random.uniform(-3.5, 3.5, size=(32, 64))
    quantizer = Int8Quantizer()
    int8_w, scale, zero_point = quantizer.calibrate_and_quantize(weights)

    assert int8_w.dtype == np.int8
    assert int8_w.shape == weights.shape

    dequantized = quantizer.dequantize(int8_w)
    # Quantization error is tightly bounded by scale / 2
    max_error = np.max(np.abs(weights - dequantized))
    assert max_error < scale


def test_magnitude_pruning_and_distillation():
    w = np.random.normal(0, 1, size=(20, 20))
    pruned_w, mask = MagnitudePruner.prune_weights(w, target_sparsity=0.6)
    sparsity = np.mean(pruned_w == 0.0)
    assert np.isclose(sparsity, 0.6, atol=0.05)

    # Distillation loss
    t_logits = np.array([[2.0, -1.0], [0.5, 1.5]])
    s_logits = np.array([[1.8, -0.8], [0.4, 1.3]])
    labels = np.array([0, 1])

    kd = KnowledgeDistillationLoss(temperature=2.0, alpha=0.5)
    loss = kd.compute_loss(s_logits, t_logits, labels)
    assert isinstance(loss, float)
    assert loss > 0.0
