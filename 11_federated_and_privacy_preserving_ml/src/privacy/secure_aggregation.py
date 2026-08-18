r"""
Cryptographic Privacy: Shamir's Secret Sharing (k-of-n) & Pairwise Zero-Sum Masking.

Formulations:
- Shamir Polynomial: q(x) = a_0 + a_1 x + a_2 x^2 + \dots + a_{k-1} x^{k-1} \pmod p
- Lagrange Basis Interpolation:
    a_0 = \sum_{j=1}^k y_j \prod_{m \neq j} \frac{x_m}{x_m - x_j} \pmod p
- Pairwise Masking: y_u = x_u + \sum_{v > u} s_{uv} - \sum_{v < u} s_{vu} \implies \sum_u y_u = \sum_u x_u
"""

from typing import Dict, List, Tuple
import numpy as np


class ShamirSecretSharing:
    """k-of-n Polynomial Threshold Secret Sharing Scheme over Finite Field F_p."""

    def __init__(self, prime: int = 104729) -> None:
        self.p = int(prime)

    def generate_shares(self, secret: int, k: int, n: int, seed: int = 42) -> List[Tuple[int, int]]:
        """
        Splits secret into n shares such that any k shares reconstruct the secret.
        """
        rng = np.random.RandomState(seed)
        secret = int(secret) % self.p

        # Generate k-1 random polynomial coefficients: [secret, a_1, a_2, ..., a_{k-1}]
        coeffs = [secret] + [int(rng.randint(1, self.p)) for _ in range(k - 1)]

        shares = []
        for x in range(1, n + 1):
            # Evaluate polynomial q(x) = sum_{j=0}^{k-1} a_j * x^j mod p
            y = 0
            for power, coeff in enumerate(coeffs):
                y = (y + coeff * (x ** power)) % self.p
            shares.append((x, y))

        return shares

    def reconstruct_secret(self, shares: List[Tuple[int, int]]) -> int:
        """Reconstructs secret via Lagrange polynomial interpolation at x=0."""
        secret = 0
        k = len(shares)

        for j in range(k):
            x_j, y_j = shares[j]
            # Compute Lagrange basis polynomial l_j(0) = prod_{m != j} (-x_m) / (x_j - x_m) mod p
            num = 1
            den = 1
            for m in range(k):
                if m == j:
                    continue
                x_m, _ = shares[m]
                num = (num * (- x_m)) % self.p
                den = (den * (x_j - x_m)) % self.p

            # Modular inverse of denominator: den^{-1} mod p
            den_inv = pow(den, self.p - 2, self.p)
            l_j = (num * den_inv) % self.p
            secret = (secret + y_j * l_j) % self.p

        return (secret + self.p) % self.p


class PairwiseMaskedSecureAggregator:
    """
    Secure Aggregation via Pairwise Zero-Sum Random Masking (Bonawitz et al., 2017).
    """

    def __init__(self, num_clients: int, vector_dim: int, seed: int = 42) -> None:
        self.K = num_clients
        self.D = vector_dim
        rng = np.random.RandomState(seed)

        # Generate symmetric shared pairwise random keys S_{uv}
        self.pairwise_masks: Dict[Tuple[int, int], np.ndarray] = {}
        for u in range(num_clients):
            for v in range(u + 1, num_clients):
                mask = rng.normal(0, 10.0, size=vector_dim)
                self.pairwise_masks[(u, v)] = mask
                self.pairwise_masks[(v, u)] = - mask

    def mask_client_vector(self, client_id: int, x_u: np.ndarray) -> np.ndarray:
        """
        Masks client vector: y_u = x_u + sum_{v != u} s_{uv}
        """
        masked = x_u.copy().astype(np.float64)
        for v in range(self.K):
            if v != client_id:
                masked += self.pairwise_masks[(client_id, v)]
        return masked

    def aggregate_masked_vectors(self, masked_vectors: List[np.ndarray]) -> np.ndarray:
        """
        All pairwise masks cancel identically to zero: sum y_u = sum x_u
        """
        return np.sum(masked_vectors, axis=0)
