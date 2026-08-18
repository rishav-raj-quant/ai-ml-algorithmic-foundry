r"""
Continuous Distribution & Concept Drift Diagnostics: PSI, Wasserstein Distance & Sequential CUSUM.

Formulations:
- Population Stability Index (PSI):
    \text{PSI} = \sum_{b=1}^B (P_b - Q_b) \times \ln\left( \frac{P_b}{Q_b} \right)
- Wasserstein-1 Distance:
    W_1(P, Q) = \int_0^1 |F_P^{-1}(t) - F_Q^{-1}(t)| dt
- Two-Sided CUSUM Change-Point Detector:
    S_t^+ = \max(0, S_{t-1}^+ + x_t - \mu_0 - k), \quad S_t^- = \max(0, S_{t-1}^- - x_t + \mu_0 - k)
"""

from typing import Optional, Tuple
import numpy as np


class PopulationStabilityIndex:
    """Computes Population Stability Index (PSI) between baseline reference and production target distributions."""

    def __init__(self, n_bins: int = 10) -> None:
        self.n_bins = int(n_bins)

    def calculate_psi(self, baseline: np.ndarray, current: np.ndarray) -> float:
        """
        Interpretation:
        - PSI < 0.1: No significant drift.
        - 0.1 <= PSI < 0.2: Moderate shift.
        - PSI >= 0.2: Significant drift; triggers retraining.
        """
        b = np.asarray(baseline, dtype=float)
        c = np.asarray(current, dtype=float)

        # Equal-frequency quantile bins based on reference baseline
        quantiles = np.linspace(0.0, 1.0, self.n_bins + 1)
        bin_edges = np.quantile(b, quantiles)
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

        # Counts per bin with Laplace smoothing (+ 1e-4)
        b_counts, _ = np.histogram(b, bins=bin_edges)
        c_counts, _ = np.histogram(c, bins=bin_edges)

        P = (b_counts + 1e-4) / (len(b) + 1e-4 * self.n_bins)
        Q = (c_counts + 1e-4) / (len(c) + 1e-4 * self.n_bins)

        psi = float(np.sum((P - Q) * np.log(P / Q)))
        return max(psi, 0.0)


class WassersteinDriftDetector:
    """Continuous 1D Earth Mover's (Wasserstein-1) Distance between baseline and inference streams."""

    @staticmethod
    def compute_distance(sample_p: np.ndarray, sample_q: np.ndarray) -> float:
        """Computes exact 1D Wasserstein-1 metric via sorted quantile differences."""
        p_sorted = np.sort(sample_p)
        q_sorted = np.sort(sample_q)

        # Interpolate to common quantile mesh
        n_points = max(len(p_sorted), len(q_sorted), 100)
        quantiles = np.linspace(0.0, 1.0, n_points)

        q_p = np.quantile(p_sorted, quantiles)
        q_q = np.quantile(q_sorted, quantiles)

        w1_dist = float(np.mean(np.abs(q_p - q_q)))
        return w1_dist


class CUSUMDriftDetector:
    """Sequential Two-Sided Cumulative Sum (CUSUM) Drift & Change-Point Detector."""

    def __init__(self, target_mean: float, allowance: float = 0.5, threshold: float = 5.0) -> None:
        self.mu_0 = float(target_mean)
        self.k = float(allowance)
        self.h = float(threshold)

        self.s_pos = 0.0
        self.s_neg = 0.0

    def update(self, value: float) -> Tuple[bool, float, float]:
        """
        Returns (drift_detected, s_pos, s_neg).
        """
        x = float(value)
        self.s_pos = max(0.0, self.s_pos + x - self.mu_0 - self.k)
        self.s_neg = max(0.0, self.s_neg - x + self.mu_0 - self.k)

        drift_detected = (self.s_pos > self.h or self.s_neg > self.h)
        return drift_detected, self.s_pos, self.s_neg

    def reset(self) -> None:
        self.s_pos = 0.0
        self.s_neg = 0.0
