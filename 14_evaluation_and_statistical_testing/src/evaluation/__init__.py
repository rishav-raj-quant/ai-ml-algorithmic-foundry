r"""
Statistical Evaluation & Testing Suite: Permutation Tests, FDR Correction, ECE Calibration & Purged Cross-Validation.
"""

from .hypothesis_testing import PermutationTest, KolmogorovSmirnov2Sample, BenjaminiHochbergCorrection
from .calibration_and_metrics import ClassificationMetricsEvaluator, ExpectedCalibrationError
from .cross_validation import PurgedGroupTimeSeriesSplit, StationaryBlockBootstrap

__all__ = [
    "PermutationTest",
    "KolmogorovSmirnov2Sample",
    "BenjaminiHochbergCorrection",
    "ClassificationMetricsEvaluator",
    "ExpectedCalibrationError",
    "PurgedGroupTimeSeriesSplit",
    "StationaryBlockBootstrap",
]
