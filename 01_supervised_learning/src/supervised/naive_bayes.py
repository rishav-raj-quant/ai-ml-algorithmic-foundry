r"""
Probabilistic Classifiers: Gaussian and Multinomial Naive Bayes.

Formulations:
    P(y | x) \propto P(y) \prod_{j=1}^d P(x_j | y)
"""

from typing import Dict, List, Optional
import numpy as np


class GaussianNaiveBayes:
    """Gaussian Naive Bayes with feature-wise maximum likelihood normal distributions."""

    def __init__(self, eps: float = 1e-9) -> None:
        self.eps = float(eps)
        self.classes_: Optional[np.ndarray] = None
        self.priors_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.vars_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y).ravel()
        self.classes_ = np.unique(y_vec)
        n_classes = len(self.classes_)
        d = X_mat.shape[1]

        self.priors_ = np.zeros(n_classes)
        self.means_ = np.zeros((n_classes, d))
        self.vars_ = np.zeros((n_classes, d))

        for idx, c in enumerate(self.classes_):
            X_c = X_mat[y_vec == c]
            self.priors_[idx] = len(X_c) / len(X_mat)
            self.means_[idx] = np.mean(X_c, axis=0)
            self.vars_[idx] = np.var(X_c, axis=0) + self.eps

        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        n_classes = len(self.classes_)
        log_probs = np.zeros((n, n_classes))

        for idx in range(n_classes):
            prior_log = np.log(self.priors_[idx])
            mean = self.means_[idx]
            var = self.vars_[idx]
            # Gaussian log-likelihood
            log_lik = - 0.5 * np.sum(np.log(2.0 * np.pi * var) + ((X - mean) ** 2) / var, axis=1)
            log_probs[:, idx] = prior_log + log_lik

        return log_probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        log_probs = self.predict_log_proba(X)
        best_indices = np.argmax(log_probs, axis=1)
        return self.classes_[best_indices]


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes with Laplace / Lidstone smoothing for count/text data."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.classes_: Optional[np.ndarray] = None
        self.feature_log_prob_: Optional[np.ndarray] = None
        self.class_log_prior_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialNaiveBayes":
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y).ravel()
        self.classes_ = np.unique(y_vec)
        n_classes = len(self.classes_)
        d = X_mat.shape[1]

        self.class_log_prior_ = np.zeros(n_classes)
        self.feature_log_prob_ = np.zeros((n_classes, d))

        for idx, c in enumerate(self.classes_):
            X_c = X_mat[y_vec == c]
            self.class_log_prior_[idx] = np.log(len(X_c) / len(X_mat))
            # Smoothed word count: theta_{cj} = (N_{cj} + alpha) / (N_c + alpha * d)
            feature_counts = np.sum(X_c, axis=0) + self.alpha
            total_count = float(np.sum(feature_counts))
            self.feature_log_prob_[idx] = np.log(feature_counts / total_count)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        log_probs = X @ self.feature_log_prob_.T + self.class_log_prior_
        return self.classes_[np.argmax(log_probs, axis=1)]
