r"""
Financial & Non-IID Resampling: Purged & Embargoed Time-Series Cross-Validation & Stationary Block Bootstrap.

Formulations:
- Purging: Drops training labels whose evaluation window overlaps with test prediction times.
- Embargo: Inserts a post-test time buffer to eliminate autoregressive / serial correlation leakage.
"""

from typing import Generator, List, Optional, Tuple
import numpy as np


class PurgedGroupTimeSeriesSplit:
    """
    Purged and Embargoed Cross-Validation (Marcos Lopez de Prado, 2018).
    Prevents lookahead bias and serial information leakage in overlapping financial horizons.
    """

    def __init__(self, n_splits: int = 4, purge_window: int = 5, embargo_pct: float = 0.02) -> None:
        self.n_splits = int(n_splits)
        self.purge_window = int(purge_window)
        self.embargo_pct = float(embargo_pct)

    def split(self, n_samples: int) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        indices = np.arange(n_samples)
        fold_size = n_samples // self.n_splits
        embargo_len = int(np.ceil(n_samples * self.embargo_pct))

        for i in range(self.n_splits):
            test_start = i * fold_size
            test_end = (i + 1) * fold_size if i < self.n_splits - 1 else n_samples
            test_indices = indices[test_start:test_end]

            # Purging bounds: drop training points right before and during test window
            train_mask = np.ones(n_samples, dtype=bool)
            train_mask[test_start:test_end] = False

            # Purge pre-test overlap
            purge_start = max(0, test_start - self.purge_window)
            train_mask[purge_start:test_start] = False

            # Embargo post-test buffer
            embargo_end = min(n_samples, test_end + embargo_len)
            train_mask[test_end:embargo_end] = False

            train_indices = indices[train_mask]
            yield train_indices, test_indices


class StationaryBlockBootstrap:
    """
    Stationary Block Bootstrap (Politis & Romano, 1994) for stationary dependent time series.
    Generates random blocks with geometrically distributed block lengths.
    """

    def __init__(self, expected_block_length: int = 10, seed: int = 42) -> None:
        self.p_geom = 1.0 / float(expected_block_length)
        self.rng = np.random.RandomState(seed)

    def sample(self, series: np.ndarray, sample_length: Optional[int] = None) -> np.ndarray:
        N = len(series)
        L = sample_length or N
        bootstrapped = []

        while len(bootstrapped) < L:
            # Pick random start index
            idx = self.rng.randint(0, N)
            # Sample geometric block length
            block_len = int(self.rng.geometric(self.p_geom))

            for step in range(block_len):
                if len(bootstrapped) >= L:
                    break
                circular_idx = (idx + step) % N
                bootstrapped.append(series[circular_idx])

        return np.array(bootstrapped)
