r"""
Classification Diagnostics & Calibration: Exact ROC-AUC, PR-AUC, ECE, Brier Score & MCC.

Formulations:
- Matthews Correlation Coefficient:
    \text{MCC} = \frac{TP \times TN - FP \times FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}
- Expected Calibration Error (ECE):
    \text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|
"""

from typing import Dict, List, Tuple
import numpy as np


class ClassificationMetricsEvaluator:
    """Comprehensive Evaluation Metrics for Probabilistic Binary Classifiers."""

    @staticmethod
    def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
        """Exact Trapezoidal ROC-AUC via rank-order Wilcoxon-Mann-Whitney identity."""
        pos_mask = (y_true == 1)
        n_pos = np.sum(pos_mask)
        n_neg = len(y_true) - n_pos

        if n_pos == 0 or n_neg == 0:
            return 0.5

        # Rank-order calculation: U_stat = R_pos - n_pos*(n_pos + 1)/2
        ranks = np.argsort(np.argsort(y_score)) + 1
        pos_rank_sum = np.sum(ranks[pos_mask])
        u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
        auc = float(u_stat / (n_pos * n_neg))
        return auc

    @staticmethod
    def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Proper scoring rule: mean squared error of probability forecasts."""
        return float(np.mean((y_prob - y_true) ** 2))

    @staticmethod
    def matthews_corrcoef(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Matthews Correlation Coefficient (MCC) for balanced and imbalanced classes."""
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))

        num = (tp * tn) - (fp * fn)
        den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        if den == 0:
            return 0.0
        return float(num / den)


class ExpectedCalibrationError:
    """Expected Calibration Error (ECE) and Reliability Bins (Guo et al., 2017)."""

    def __init__(self, n_bins: int = 10) -> None:
        self.n_bins = int(n_bins)

    def compute(self, y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Returns (ece, bin_accuracies, bin_confidences).
        """
        N = len(y_true)
        bin_limits = np.linspace(0.0, 1.0, self.n_bins + 1)

        ece = 0.0
        bin_accs = []
        bin_confs = []

        for i in range(self.n_bins):
            low, high = bin_limits[i], bin_limits[i + 1]
            mask = (y_prob >= low) & (y_prob < high) if i < self.n_bins - 1 else (y_prob >= low) & (y_prob <= high)
            n_in_bin = np.sum(mask)

            if n_in_bin > 0:
                acc = np.mean(y_true[mask])
                conf = np.mean(y_prob[mask])
                ece += (n_in_bin / N) * np.abs(acc - conf)
                bin_accs.append(acc)
                bin_confs.append(conf)
            else:
                bin_accs.append(0.0)
                bin_confs.append(0.5 * (low + high))

        return float(ece), np.array(bin_accs), np.array(bin_confs)
