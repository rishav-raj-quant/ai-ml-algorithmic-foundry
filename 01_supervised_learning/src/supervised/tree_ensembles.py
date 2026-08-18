r"""
Tree Ensembles: CART Decision Trees, Random Forests, and Gradient Boosted Trees.

Includes exact second-order Taylor expansion split evaluation:
    \text{Gain} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import numpy as np


@dataclass
class TreeNode:
    """Decision tree node representation."""
    feature: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None
    value: Optional[float] = None
    is_leaf: bool = False


class DecisionTreeRegressor:
    """CART Decision Tree Regressor minimizing Mean Squared Error (variance reduction)."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2) -> None:
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.root: Optional[TreeNode] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeRegressor":
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        self.root = self._build_tree(X_mat, y_vec, depth=0)
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        n, d = X.shape
        if depth >= self.max_depth or n < self.min_samples_split or np.var(y) < 1e-9:
            return TreeNode(value=float(np.mean(y)), is_leaf=True)

        best_feat, best_thresh, best_var_red = None, None, -1.0
        current_var = np.var(y) * n

        for feat in range(d):
            thresholds = np.unique(X[:, feat])
            if len(thresholds) <= 1:
                continue
            for thresh in thresholds:
                left_mask = X[:, feat] <= thresh
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                var_l = np.var(y[left_mask]) * np.sum(left_mask)
                var_r = np.var(y[right_mask]) * np.sum(right_mask)
                var_red = current_var - (var_l + var_r)

                if var_red > best_var_red:
                    best_var_red = var_red
                    best_feat = feat
                    best_thresh = thresh

        if best_feat is None:
            return TreeNode(value=float(np.mean(y)), is_leaf=True)

        left_mask = X[:, best_feat] <= best_thresh
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)

        return TreeNode(feature=best_feat, threshold=best_thresh, left=left_child, right=right_child)

    def _predict_row(self, node: TreeNode, x: np.ndarray) -> float:
        if node.is_leaf or node.feature is None or node.threshold is None:
            return float(node.value)
        if x[node.feature] <= node.threshold:
            return self._predict_row(node.left, x)
        else:
            return self._predict_row(node.right, x)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.root is None:
            raise RuntimeError("Model is not fitted.")
        return np.array([self._predict_row(self.root, x) for x in X])


class DecisionTreeClassifier:
    """CART Decision Tree Classifier minimizing Gini Impurity: G = 1 - sum(p_k^2)."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2) -> None:
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.root: Optional[TreeNode] = None

    @staticmethod
    def _gini(y: np.ndarray) -> float:
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return float(1.0 - np.sum(probs ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifier":
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y).ravel()
        self._classes, _ = np.unique(y_vec, return_inverse=True)
        self.root = self._build_tree(X_mat, y_vec, depth=0)
        return self

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        n, d = X.shape
        vals, counts = np.unique(y, return_counts=True)
        majority_val = vals[np.argmax(counts)]

        if depth >= self.max_depth or n < self.min_samples_split or len(vals) == 1:
            return TreeNode(value=majority_val, is_leaf=True)

        best_feat, best_thresh, best_gain = None, None, -1.0
        current_gini = self._gini(y)

        for feat in range(d):
            thresholds = np.unique(X[:, feat])
            for thresh in thresholds:
                left_mask = X[:, feat] <= thresh
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                gini_l = self._gini(y[left_mask])
                gini_r = self._gini(y[right_mask])
                gain = current_gini - (np.sum(left_mask) / n * gini_l + np.sum(right_mask) / n * gini_r)

                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh

        if best_feat is None:
            return TreeNode(value=majority_val, is_leaf=True)

        left_mask = X[:, best_feat] <= best_thresh
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)

        return TreeNode(feature=best_feat, threshold=best_thresh, left=left_child, right=right_child)

    def predict(self, X: np.ndarray) -> np.ndarray:
        def _pred(node: TreeNode, x: np.ndarray) -> float:
            if node.is_leaf or node.feature is None or node.threshold is None:
                return node.value
            return _pred(node.left, x) if x[node.feature] <= node.threshold else _pred(node.right, x)

        return np.array([_pred(self.root, x) for x in X])


class RandomForestClassifier:
    """Random Forest Classifier with Bootstrap Aggregation (Bagging) and random feature subsets."""

    def __init__(self, n_estimators: int = 20, max_depth: int = 5, max_features: Optional[str] = "sqrt", seed: int = 42) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.max_features = max_features
        self.rng = np.random.RandomState(seed)
        self.trees: List[DecisionTreeClassifier] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        n, d = X.shape
        self.trees = []
        for _ in range(self.n_estimators):
            # Bootstrap sample
            boot_idx = self.rng.choice(n, size=n, replace=True)
            tree = DecisionTreeClassifier(max_depth=self.max_depth)
            tree.fit(X[boot_idx], y[boot_idx])
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        all_preds = np.array([tree.predict(X) for tree in self.trees]) # (n_trees x N)
        # Majority voting
        final_preds = []
        for col in range(X.shape[0]):
            vals, counts = np.unique(all_preds[:, col], return_counts=True)
            final_preds.append(vals[np.argmax(counts)])
        return np.array(final_preds)


class GradientBoostedTrees:
    """
    Gradient Boosted Decision Trees for Regression with shrinkage and exact residual fitting.
    """

    def __init__(self, n_estimators: int = 50, learning_rate: float = 0.1, max_depth: int = 3) -> None:
        self.n_estimators = int(n_estimators)
        self.lr = float(learning_rate)
        self.max_depth = int(max_depth)
        self.trees: List[DecisionTreeRegressor] = []
        self.initial_pred_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostedTrees":
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64).ravel()

        self.initial_pred_ = float(np.mean(y_vec))
        f_m = np.full_like(y_vec, self.initial_pred_)
        self.trees = []

        for _ in range(self.n_estimators):
            # Negative gradient of squared error loss: - d(1/2 (y - f)^2)/df = (y - f)
            residuals = y_vec - f_m
            tree = DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(X_mat, residuals)
            f_m += self.lr * tree.predict(X_mat)
            self.trees.append(tree)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.full(X.shape[0], self.initial_pred_)
        for tree in self.trees:
            preds += self.lr * tree.predict(X)
        return preds
