r"""
Rigorous Statistical Hypothesis Testing: Permutation Testing, 2-Sample KS & Benjamini-Hochberg FDR.

Formulations:
- Two-Sample Kolmogorov-Smirnov Statistic:
    D = \sup_x |F_1(x) - F_2(x)|
- Benjamini-Hochberg Procedure:
    k = \max \left\{ i : P_{(i)} \le \frac{i}{m} Q \right\}, \quad q_i = \min_{j \ge i} \left\{ \min\left( 1, \frac{m}{j} P_{(j)} \right) \right\}
"""

from typing import List, Optional, Tuple
import numpy as np


class PermutationTest:
    """Exact Monte Carlo Two-Sample Permutation Test for arbitrary statistics."""

    @staticmethod
    def test_difference(
        sample_a: np.ndarray,
        sample_b: np.ndarray,
        n_permutations: int = 1000,
        seed: int = 42,
    ) -> Tuple[float, float]:
        """
        Returns (observed_statistic, empirical_p_value).
        """
        rng = np.random.RandomState(seed)
        a = np.asarray(sample_a, dtype=float)
        b = np.asarray(sample_b, dtype=float)
        n_a = len(a)

        obs_stat = float(np.abs(np.mean(a) - np.mean(b)))
        combined = np.concatenate([a, b])
        n_total = len(combined)

        perm_stats = []
        for _ in range(n_permutations):
            shuffled = rng.permutation(combined)
            perm_a = shuffled[:n_a]
            perm_b = shuffled[n_a:]
            stat = np.abs(np.mean(perm_a) - np.mean(perm_b))
            perm_stats.append(stat)

        p_value = float((np.sum(np.array(perm_stats) >= obs_stat) + 1.0) / (n_permutations + 1.0))
        return obs_stat, p_value


class KolmogorovSmirnov2Sample:
    """Two-Sample Kolmogorov-Smirnov Test for equality of continuous distributions."""

    @staticmethod
    def test(sample1: np.ndarray, sample2: np.ndarray) -> Tuple[float, float]:
        n1 = len(sample1)
        n2 = len(sample2)
        s1 = np.sort(sample1)
        s2 = np.sort(sample2)

        data_all = np.concatenate([s1, s2])
        # Empirical CDFs evaluated at all observation points
        cdf1 = np.searchsorted(s1, data_all, side="right") / float(n1)
        cdf2 = np.searchsorted(s2, data_all, side="right") / float(n2)

        # Supremum distance
        d_stat = float(np.max(np.abs(cdf1 - cdf2)))

        # Asymptotic p-value approximation via Kolmogorov limiting distribution
        en = np.sqrt(n1 * n2 / (n1 + n2))
        lambda_val = (en + 0.12 + 0.11 / en) * d_stat

        # Sum terms of Kolmogorov distribution
        j = np.arange(1, 101)
        p_val = float(2.0 * np.sum((-1.0) ** (j - 1) * np.exp(- 2.0 * (lambda_val ** 2) * (j ** 2))))
        p_val = float(np.clip(p_val, 0.0, 1.0))

        return d_stat, p_val


class BenjaminiHochbergCorrection:
    """Benjamini-Hochberg False Discovery Rate (FDR) Multi-Testing Correction."""

    @staticmethod
    def adjust_pvalues(p_values: np.ndarray, fdr_threshold: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (adjusted_q_values, is_significant_mask).
        """
        p_vals = np.asarray(p_values, dtype=float)
        m = len(p_vals)
        sort_order = np.argsort(p_vals)
        ranked_p = p_vals[sort_order]

        # Step-up correction: q_i = min_{j >= i} (m / j * p_j)
        q_vals = np.zeros(m)
        cum_min = 1.0
        for i in reversed(range(m)):
            rank = i + 1
            raw_q = (m / rank) * ranked_p[i]
            cum_min = min(cum_min, raw_q)
            q_vals[i] = cum_min

        # Restore original order
        adjusted_q = np.zeros(m)
        adjusted_q[sort_order] = np.clip(q_vals, 0.0, 1.0)

        is_significant = (adjusted_q <= fdr_threshold)
        return adjusted_q, is_significant
