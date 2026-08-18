r"""
Streaming Data Structures & Probabilistic Sketches: Count-Min Sketch, HyperLogLog & Reservoir Sampling.

Formulations:
- Count-Min Sketch:
    \hat{a}_i = \min_{j=1 \dots d} C[j, h_j(i)], \quad \text{guarantees } a_i \le \hat{a}_i \le a_i + \epsilon \|a\|_1 \text{ with prob } 1 - \delta
- HyperLogLog Cardinality:
    E = \alpha_m m^2 \left( \sum_{j=1}^m 2^{-M[j]} \right)^{-1}, \quad \text{standard error } \approx \frac{1.04}{\sqrt{m}}
- Reservoir Sampling (Algorithm R):
    P(\text{item } t \text{ selected}) = \frac{k}{t}, \quad \text{preserves uniform probability } \frac{k}{N}
"""

import hashlib
import struct
from typing import Any, List, Optional
import numpy as np


class CountMinSketch:
    """Count-Min Sketch for frequency estimation under sublinear memory bounds."""

    def __init__(self, width: int = 1000, depth: int = 5, seed: int = 42) -> None:
        self.w = int(width)
        self.d = int(depth)
        self.table = np.zeros((self.d, self.w), dtype=np.int64)
        rng = np.random.RandomState(seed)
        # Random linear hash parameters: (a * x + b) mod p mod w
        self.hash_a = rng.randint(1, 100000, size=self.d)
        self.hash_b = rng.randint(0, 100000, size=self.d)
        self.p = 1000003

    def _hash(self, key: str, i: int) -> int:
        h = int(hashlib.md5(key.encode()).hexdigest(), 16) % self.p
        return int((self.hash_a[i] * h + self.hash_b[i]) % self.p % self.w)

    def add(self, key: str, count: int = 1) -> None:
        for i in range(self.d):
            col = self._hash(key, i)
            self.table[i, col] += count

    def estimate(self, key: str) -> int:
        """Returns point frequency estimate min_i C[i, h_i(key)]."""
        return int(min(self.table[i, self._hash(key, i)] for i in range(self.d)))


class HyperLogLog:
    """HyperLogLog (HLL) Probabilistic Distinct Elements / Cardinality Estimator (Flajolet et al., 2007)."""

    def __init__(self, precision_bits: int = 8) -> None:
        if not (4 <= precision_bits <= 16):
            raise ValueError("precision_bits p must be in [4, 16].")
        self.p = int(precision_bits)
        self.m = 1 << self.p  # Number of buckets: 2^p
        self.registers = np.zeros(self.m, dtype=np.uint8)

        # Alpha bias correction constant
        if self.m == 16:
            self.alpha_m = 0.673
        elif self.m == 32:
            self.alpha_m = 0.697
        elif self.m == 64:
            self.alpha_m = 0.709
        else:
            self.alpha_m = 0.7213 / (1.0 + 1.079 / self.m)

    @staticmethod
    def _clz(x: int, max_bits: int = 32) -> int:
        """Count leading zeros + 1 (position of first 1-bit from MSB)."""
        if x == 0:
            return max_bits
        return (max_bits - x.bit_length()) + 1

    def add(self, item: str) -> None:
        # 64-bit Murmur/MD5 hash
        h = int(hashlib.md5(str(item).encode()).hexdigest()[:16], 16)
        # Top p bits index bucket j
        j = h >> (64 - self.p)
        # Remaining 64-p bits determine rank / run of leading zeros
        w = h & ((1 << (64 - self.p)) - 1)
        rank = self._clz(w, max_bits=64 - self.p)
        self.registers[j] = max(self.registers[j], rank)

    def count(self) -> float:
        """Harmonic mean estimate with small-range LinearCounting correction."""
        # Harmonic mean of 2^{-M[j]}
        harmonic_sum = np.sum(2.0 ** (- self.registers.astype(float)))
        raw_estimate = self.alpha_m * (self.m ** 2) / harmonic_sum

        # Small range correction for sparse registers
        if raw_estimate <= 2.5 * self.m:
            zeros = np.sum(self.registers == 0)
            if zeros != 0:
                return float(self.m * np.log(self.m / zeros))

        return float(raw_estimate)


class ReservoirSampler:
    """Algorithm R for online uniform sampling of k elements from an arbitrary stream."""

    def __init__(self, capacity: int = 100, seed: int = 42) -> None:
        self.k = int(capacity)
        self.reservoir: List[Any] = []
        self.total_seen = 0
        self.rng = np.random.RandomState(seed)

    def feed(self, item: Any) -> None:
        self.total_seen += 1
        if len(self.reservoir) < self.k:
            self.reservoir.append(item)
        else:
            # Replace element with probability k / total_seen
            j = self.rng.randint(0, self.total_seen)
            if j < self.k:
                self.reservoir[j] = item

    def get_sample(self) -> List[Any]:
        return list(self.reservoir)
