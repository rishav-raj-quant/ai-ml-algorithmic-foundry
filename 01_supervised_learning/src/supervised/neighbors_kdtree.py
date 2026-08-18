r"""
Spatial Partitioning KD-Tree and Exact k-Nearest Neighbors (k-NN).

Implements recursive median-split hyper-rectangle spatial trees with pruning.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import heapq


@dataclass
class KDNode:
    """Node in high-dimensional KD-Tree."""
    point: np.ndarray
    index: int
    split_axis: int
    left: Optional["KDNode"] = None
    right: Optional["KDNode"] = None


class KDTree:
    """k-Dimensional Tree spatial index with O(log N) average query time."""

    def __init__(self, data: np.ndarray) -> None:
        self.data = np.asarray(data, dtype=np.float64)
        self.d = self.data.shape[1]
        indices = np.arange(len(self.data))
        self.root = self._build_tree(indices, depth=0)

    def _build_tree(self, indices: np.ndarray, depth: int) -> Optional[KDNode]:
        if len(indices) == 0:
            return None
        axis = depth % self.d
        sorted_order = np.argsort(self.data[indices, axis])
        sorted_indices = indices[sorted_order]
        median_idx = len(sorted_indices) // 2

        node_idx = sorted_indices[median_idx]
        left_indices = sorted_indices[:median_idx]
        right_indices = sorted_indices[median_idx + 1:]

        return KDNode(
            point=self.data[node_idx],
            index=node_idx,
            split_axis=axis,
            left=self._build_tree(left_indices, depth + 1),
            right=self._build_tree(right_indices, depth + 1),
        )

    def query_k_nearest(self, target: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Finds k nearest neighbor indices and Euclidean distances using max-heap branch-and-bound.
        """
        # Max-heap storing (-dist, index)
        heap: List[Tuple[float, int]] = []

        def _search(node: Optional[KDNode]) -> None:
            if node is None:
                return

            dist = float(np.linalg.norm(node.point - target))
            if len(heap) < k:
                heapq.heappush(heap, (-dist, node.index))
            elif dist < -heap[0][0]:
                heapq.heapreplace(heap, (-dist, node.index))

            axis = node.split_axis
            diff = target[axis] - node.point[axis]

            first_branch = node.left if diff <= 0 else node.right
            second_branch = node.right if diff <= 0 else node.left

            _search(first_branch)

            # Check if second branch can contain a closer point: |diff| < current_max_dist
            max_dist = -heap[0][0] if len(heap) >= k else np.inf
            if abs(diff) < max_dist:
                _search(second_branch)

        _search(self.root)

        sorted_heap = sorted([(-d, idx) for d, idx in heap])
        distances = np.array([d for d, idx in sorted_heap])
        indices = np.array([idx for d, idx in sorted_heap])
        return distances, indices


class KNeighborsClassifier:
    """k-Nearest Neighbors Classifier with optional KD-Tree acceleration."""

    def __init__(self, n_neighbors: int = 5, use_kdtree: bool = True) -> None:
        self.k = int(n_neighbors)
        self.use_kdtree = use_kdtree
        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self.tree_: Optional[KDTree] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNeighborsClassifier":
        self.X_train_ = np.asarray(X, dtype=np.float64)
        self.y_train_ = np.asarray(y).ravel()
        if self.use_kdtree and self.X_train_.shape[1] <= 20:
            self.tree_ = KDTree(self.X_train_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_test = np.asarray(X, dtype=np.float64)
        n_queries = len(X_test)
        predictions = []

        for i in range(n_queries):
            query = X_test[i]
            if self.tree_ is not None:
                _, neighbor_indices = self.tree_.query_k_nearest(query, k=self.k)
            else:
                dists = np.linalg.norm(self.X_train_ - query, axis=1)
                neighbor_indices = np.argsort(dists)[:self.k]

            neighbor_labels = self.y_train_[neighbor_indices]
            vals, counts = np.unique(neighbor_labels, return_counts=True)
            predictions.append(vals[np.argmax(counts)])

        return np.array(predictions)
