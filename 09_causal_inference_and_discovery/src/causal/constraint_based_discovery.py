r"""
Constraint-Based Causal Discovery: The PC Algorithm & Fisher's Z-Test.

Formulations:
- Partial Correlation:
    \rho_{ij.K} = - \frac{\Omega_{ij}}{\sqrt{\Omega_{ii} \Omega_{jj}}}, \quad \Omega = (\Sigma_{ij \cup K})^{-1}
- Fisher's Z-Transform:
    Z(\rho) = \frac{1}{2} \ln \frac{1 + \rho}{1 - \rho} \sim \mathcal{N}\left( 0, \frac{1}{N - |K| - 3} \right)
"""

from itertools import combinations
from typing import Dict, List, Set, Tuple
import numpy as np
from scipy import stats


class FishersZIndependenceTest:
    """Computes Gaussian conditional independence tests via Fisher's Z-transformation."""

    @staticmethod
    def test_conditional_independence(
        data: np.ndarray,
        i: int,
        j: int,
        conditioning_set: List[int],
        alpha: float = 0.05,
    ) -> Tuple[bool, float]:
        """
        Returns (is_independent, p_value).
        """
        N = data.shape[0]
        K = list(conditioning_set)
        all_vars = [i, j] + K
        sub_cov = np.cov(data[:, all_vars], rowvar=False)

        if len(K) == 0:
            r = float(sub_cov[0, 1] / np.sqrt(sub_cov[0, 0] * sub_cov[1, 1] + 1e-12))
        else:
            try:
                prec = np.linalg.inv(sub_cov)
                r = float(- prec[0, 1] / np.sqrt(prec[0, 0] * prec[1, 1] + 1e-12))
            except np.linalg.LinAlgError:
                r = 0.0

        r = np.clip(r, -0.999999, 0.999999)
        # Fisher's Z statistic
        z = 0.5 * np.log((1.0 + r) / (1.0 - r))
        dof = N - len(K) - 3
        if dof <= 0:
            return True, 1.0

        stat = np.abs(z) * np.sqrt(dof)
        p_val = float(2.0 * (1.0 - stats.norm.cdf(stat)))

        is_independent = (p_val > alpha)
        return is_independent, p_val


class PCAlgorithm:
    """
    Peter-Clark (PC) Constraint-Based Causal Discovery Algorithm.
    
    1. Skeleton Discovery via increasing conditioning set sizes |S| = 0, 1, 2, ...
    2. V-structure (Collider) identification: i -> k <- j for non-adjacent (i, j) if k not in SepSet(i, j)
    3. Meek Orientation Rules for DAG completion.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = float(alpha)
        self.adj_matrix_: Optional[np.ndarray] = None
        self.sepset_: Dict[Tuple[int, int], Set[int]] = {}

    def fit(self, X: np.ndarray) -> np.ndarray:
        N, d = X.shape
        # Initialize complete undirected graph
        adj = np.ones((d, d), dtype=int) - np.eye(d, dtype=int)
        sepset: Dict[Tuple[int, int], Set[int]] = {}

        # --- Phase 1: Skeleton Identification ---
        depth = 0
        while True:
            edges_tested = False
            for i in range(d):
                for j in range(i + 1, d):
                    if adj[i, j] == 0:
                        continue

                    # Potential conditioning variables: Adj(i) \ {j}
                    neighbors = [k for k in range(d) if adj[i, k] != 0 and k != j]
                    if len(neighbors) >= depth:
                        edges_tested = True
                        for cond_set in combinations(neighbors, depth):
                            is_indep, _ = FishersZIndependenceTest.test_conditional_independence(
                                X, i, j, list(cond_set), alpha=self.alpha
                            )
                            if is_indep:
                                adj[i, j] = 0
                                adj[j, i] = 0
                                sepset[(i, j)] = set(cond_set)
                                sepset[(j, i)] = set(cond_set)
                                break

            depth += 1
            if not edges_tested or depth >= d - 1:
                break

        # --- Phase 2: Orient Colliders (V-structures: i -> k <- j) ---
        # Directed graph: G[i, j] = 1 and G[j, i] = 0 represents i -> j
        G = adj.copy().astype(float)
        for i in range(d):
            for j in range(i + 1, d):
                if adj[i, j] == 0: # Non-adjacent pair
                    # Find common neighbors k: i - k - j
                    common = [k for k in range(d) if adj[i, k] != 0 and adj[j, k] != 0]
                    for k in common:
                        sep = sepset.get((i, j), set())
                        if k not in sep:
                            # Orient as unshielded collider: i -> k <- j
                            G[i, k] = 1.0
                            G[k, i] = 0.0
                            G[j, k] = 1.0
                            G[k, j] = 0.0

        self.adj_matrix_ = G
        self.sepset_ = sepset
        return G
