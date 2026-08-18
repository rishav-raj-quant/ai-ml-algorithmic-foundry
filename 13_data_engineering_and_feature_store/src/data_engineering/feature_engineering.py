r"""
Advanced Feature Engineering: Out-of-Fold Target Encoding, Weight of Evidence (WoE) & MICE Imputation.

Formulations:
- Smoothed Target Encoding:
    S_i = \lambda(n_i) \bar{y}_i + (1 - \lambda(n_i)) \bar{y}_{\text{global}}, \quad \lambda(n) = \frac{1}{1 + \exp(-(n - k)/f)}
- Weight of Evidence & Information Value:
    \text{WoE}_i = \ln\left( \frac{P(Y=1 | X=i)}{P(Y=0 | X=i)} \right) = \ln\left( \frac{\text{Good}_i / \text{Good}_{\text{total}}}{\text{Bad}_i / \text{Bad}_{\text{total}}} \right)
    \text{IV} = \sum_i (\% \text{Good}_i - \% \text{Bad}_i) \times \text{WoE}_i
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


class OutOfFoldTargetEncoder:
    """Out-of-Fold Target Encoding with Empirical Bayes Smoothing to prevent target leakage."""

    def __init__(self, n_splits: int = 5, smoothing: float = 10.0, cv_seed: int = 42) -> None:
        self.n_splits = int(n_splits)
        self.smoothing = float(smoothing)
        self.seed = int(cv_seed)
        self.global_mean_: float = 0.0
        self.encoding_map_: Dict[Any, float] = {}

    def fit_transform(self, categories: np.ndarray, targets: np.ndarray) -> np.ndarray:
        N = len(categories)
        self.global_mean_ = float(np.mean(targets))
        encoded = np.zeros(N, dtype=np.float64)

        # Create stratified/random folds
        rng = np.random.RandomState(self.seed)
        indices = rng.permutation(N)
        folds = np.array_split(indices, self.n_splits)

        for fold_idx, val_indices in enumerate(folds):
            train_mask = np.ones(N, dtype=bool)
            train_mask[val_indices] = False

            train_cats = categories[train_mask]
            train_y = targets[train_mask]

            # Compute smoothed encoding on train fold
            fold_map = {}
            for cat in np.unique(train_cats):
                cat_mask = (train_cats == cat)
                n_cat = np.sum(cat_mask)
                mean_cat = np.mean(train_y[cat_mask])
                # Empirical Bayes smoothing weight: lambda = n / (n + smoothing)
                weight = float(n_cat / (n_cat + self.smoothing))
                smoothed_val = weight * mean_cat + (1.0 - weight) * self.global_mean_
                fold_map[cat] = smoothed_val

            # Apply to validation fold
            for i in val_indices:
                encoded[i] = fold_map.get(categories[i], self.global_mean_)

        # Final full dataset encoding map for future inference
        self.encoding_map_ = {}
        for cat in np.unique(categories):
            cat_mask = (categories == cat)
            n_cat = np.sum(cat_mask)
            mean_cat = np.mean(targets[cat_mask])
            weight = float(n_cat / (n_cat + self.smoothing))
            self.encoding_map_[cat] = weight * mean_cat + (1.0 - weight) * self.global_mean_

        return encoded

    def transform(self, categories: np.ndarray) -> np.ndarray:
        return np.array([self.encoding_map_.get(c, self.global_mean_) for c in categories])


class WeightOfEvidenceEncoder:
    """Weight of Evidence (WoE) and Information Value (IV) for Credit Risk & Binary Classification."""

    def __init__(self) -> None:
        self.woe_map_: Dict[Any, float] = {}
        self.information_value_: float = 0.0

    def fit_transform(self, categories: np.ndarray, binary_target: np.ndarray) -> np.ndarray:
        total_goods = np.sum(binary_target == 1)
        total_bads = np.sum(binary_target == 0)

        if total_goods == 0 or total_bads == 0:
            raise ValueError("Target must contain both positive (1) and negative (0) classes.")

        self.woe_map_ = {}
        iv = 0.0

        for cat in np.unique(categories):
            mask = (categories == cat)
            goods_cat = np.sum((binary_target == 1) & mask) + 0.5 # Laplace smoothing
            bads_cat = np.sum((binary_target == 0) & mask) + 0.5

            prop_good = goods_cat / (total_goods + 1.0)
            prop_bad = bads_cat / (total_bads + 1.0)

            woe = float(np.log(prop_good / prop_bad))
            self.woe_map_[cat] = woe
            iv += (prop_good - prop_bad) * woe

        self.information_value_ = float(iv)
        return np.array([self.woe_map_[c] for c in categories])


class MultivariateImputerMICE:
    """Multivariate Imputation by Chained Equations (MICE) with ridge regression conditionals."""

    def __init__(self, max_iter: int = 10, alpha: float = 1.0) -> None:
        self.max_iter = int(max_iter)
        self.alpha = float(alpha)

    def fit_transform(self, X_with_nan: np.ndarray) -> np.ndarray:
        X = X_with_nan.copy().astype(np.float64)
        N, d = X.shape
        nan_masks = np.isnan(X)

        if not nan_masks.any():
            return X

        # Step 1: Initial mean imputation
        for j in range(d):
            col = X[:, j]
            valid_vals = col[~nan_masks[:, j]]
            mean_val = np.mean(valid_vals) if len(valid_vals) > 0 else 0.0
            X[nan_masks[:, j], j] = mean_val

        # Step 2: Chained regression cycles
        for _ in range(self.max_iter):
            for j in range(d):
                if not nan_masks[:, j].any():
                    continue

                missing_rows = nan_masks[:, j]
                observed_rows = ~missing_rows

                other_cols = [k for k in range(d) if k != j]
                X_train = X[observed_rows][:, other_cols]
                y_train = X[observed_rows, j]

                X_miss = X[missing_rows][:, other_cols]

                # Ridge regression fit
                X_design = np.column_stack([np.ones(len(y_train)), X_train])
                gram = X_design.T @ X_design + self.alpha * np.eye(X_design.shape[1])
                beta = np.linalg.solve(gram, X_design.T @ y_train)

                # Impute missing values
                X_miss_design = np.column_stack([np.ones(len(X_miss)), X_miss])
                X[missing_rows, j] = X_miss_design @ beta

        return X
