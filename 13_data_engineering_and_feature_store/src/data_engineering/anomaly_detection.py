r"""
Anomaly & Outlier Detection: Isolation Forest (iForest) & Local Outlier Factor (LOF).

Formulations:
- Isolation Forest Anomaly Score:
    s(x, n) = 2^{-\frac{\mathbb{E}[h(x)]}{c(n)}}, \quad c(n) = 2 \ln(n - 1) + 0.5772156649 - \frac{2(n-1)}{n}
- Local Outlier Factor:
    \text{LOF}_k(p) = \frac{\sum_{o \in N_k(p)} \frac{\text{lrd}(o)}{\text{lrd}(p)}}{|N_k(p)|}
"""

from typing import List, Optional, Tuple
import numpy as np


class IsolationTreeNode:
    """Node in an Isolation Tree."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.split_feature: Optional[int] = None
        self.split_value: Optional[float] = None
        self.left: Optional["IsolationTreeNode"] = None
        self.right: Optional["IsolationTreeNode"] = None
        self.is_leaf = True


class IsolationTree:
    """Single Isolation Tree recursively partitioning data via uniform random splits."""

    def __init__(self, max_depth: int) -> None:
        self.max_depth = max_depth
        self.root: Optional[IsolationTreeNode] = None

    def fit(self, X: np.ndarray, current_depth: int, rng: np.random.RandomState) -> IsolationTreeNode:
        n_samples, n_features = X.shape

        node = IsolationTreeNode(size=n_samples)
        if current_depth >= self.max_depth or n_samples <= 1:
            return node

        # Pick random feature and uniform split value
        feat = rng.randint(0, n_features)
        feat_vals = X[:, feat]
        min_v, max_v = np.min(feat_vals), np.max(feat_vals)

        if min_v == max_v:
            return node

        split_v = rng.uniform(min_v, max_v)
        left_mask = feat_vals < split_v
        right_mask = ~left_mask

        node.is_leaf = False
        node.split_feature = feat
        node.split_value = split_v
        node.left = self.fit(X[left_mask], current_depth + 1, rng)
        node.right = self.fit(X[right_mask], current_depth + 1, rng)
        return node

    def path_length(self, x: np.ndarray, node: IsolationTreeNode, current_depth: int) -> float:
        if node.is_leaf or node.size <= 1:
            # Add average path length of unsuccessful BST search for remaining size
            n = node.size
            c = (2.0 * (np.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n) if n > 1 else 0.0
            return current_depth + c

        if x[node.split_feature] < node.split_value:
            return self.path_length(x, node.left, current_depth + 1)
        else:
            return self.path_length(x, node.right, current_depth + 1)


class IsolationForestDetector:
    """Ensemble Isolation Forest Anomaly Detector (Liu et al., 2008)."""

    def __init__(self, n_estimators: int = 50, max_samples: int = 128, seed: int = 42) -> None:
        self.n_estimators = int(n_estimators)
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self.trees: List[IsolationTree] = []

    @staticmethod
    def _c(n: int) -> float:
        """Average path length of unsuccessful search in BST: c(n) = 2 ln(n-1) + 0.5772 - 2(n-1)/n."""
        if n <= 1:
            return 1.0
        return 2.0 * (np.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        N = len(X)
        sample_size = min(N, self.max_samples)
        max_depth = int(np.ceil(np.log2(max(sample_size, 2))))

        rng = np.random.RandomState(self.seed)
        self.trees = []

        for _ in range(self.n_estimators):
            sub_indices = rng.choice(N, size=sample_size, replace=False)
            tree = IsolationTree(max_depth=max_depth)
            tree.root = tree.fit(X[sub_indices], current_depth=0, rng=rng)
            self.trees.append(tree)

        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Computes anomaly score s(x, n) = 2^{- E[h(x)] / c(n)}.
        Scores > 0.6 indicate strong anomaly confidence.
        """
        N = len(X)
        c_n = self._c(self.max_samples)
        avg_paths = np.zeros(N)

        for tree in self.trees:
            paths = np.array([tree.path_length(X[i], tree.root, current_depth=0) for i in range(N)])
            avg_paths += paths / len(self.trees)

        scores = 2.0 ** (- avg_paths / c_n)
        return scores


class LocalOutlierFactorDetector:
    """Local Outlier Factor (LOF) Density-Based Outlier Scoring (Breunig et al., 2000)."""

    def __init__(self, n_neighbors: int = 10) -> None:
        self.k = int(n_neighbors)

    def fit_predict_scores(self, X: np.ndarray) -> np.ndarray:
        N = len(X)
        # Pairwise Euclidean distances
        dists = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)

        # k-distance and k-nearest neighbors (excluding self)
        sorted_indices = np.argsort(dists, axis=1)
        k_neighbors = sorted_indices[:, 1 : self.k + 1]
        k_dists = np.array([dists[i, k_neighbors[i, -1]] for i in range(N)])

        # Reachability distance: reach_dist(p, o) = max(k_dist(o), dist(p, o))
        reach_dists = np.zeros((N, self.k))
        for i in range(N):
            for idx_n, o in enumerate(k_neighbors[i]):
                reach_dists[i, idx_n] = max(k_dists[o], dists[i, o])

        # Local reachability density: lrd(p) = 1 / (mean reach_dist)
        lrd = 1.0 / (np.mean(reach_dists, axis=1) + 1e-12)

        # Local Outlier Factor: LOF(p) = mean(lrd(neighbors)) / lrd(p)
        lof_scores = np.zeros(N)
        for i in range(N):
            neigh_lrd_mean = np.mean(lrd[k_neighbors[i]])
            lof_scores[i] = neigh_lrd_mean / (lrd[i] + 1e-12)

        return lof_scores
