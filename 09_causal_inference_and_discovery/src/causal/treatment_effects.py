r"""
Heterogeneous & Average Treatment Effects: IPW, Propensity Matching & Doubly Robust Estimation.

Formulations:
- Inverse Probability Weighting (Horvitz-Thompson):
    \hat{\tau}_{\text{IPW}} = \frac{1}{n} \sum_{i=1}^n \left[ \frac{T_i Y_i}{e(X_i)} - \frac{(1 - T_i) Y_i}{1 - e(X_i)} \right]
- Doubly Robust Estimator (Robins et al., 1994):
    \hat{\tau}_{\text{DR}} = \frac{1}{n} \sum_{i=1}^n \left[ \left( \mu_1(X_i) + \frac{T_i (Y_i - \mu_1(X_i))}{e(X_i)} \right) - \left( \mu_0(X_i) + \frac{(1 - T_i)(Y_i - \mu_0(X_i))}{1 - e(X_i)} \right) \right]
"""

from typing import Optional, Tuple
import numpy as np


class PropensityScoreEstimator:
    r"""
    Exact Newton-Raphson (IRLS) Logistic Regression Estimator for Propensity Scores e(X) = P(T=1 | X).
    """

    def __init__(self, max_iter: int = 20, tol: float = 1e-6) -> None:
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.coef_: Optional[np.ndarray] = None

    def fit_predict_proba(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        N, d = X.shape
        X_mat = np.column_stack([np.ones(N), X])
        w = np.zeros(d + 1)

        for _ in range(self.max_iter):
            z = X_mat @ w
            probs = 1.0 / (1.0 + np.exp(- np.clip(z, -20.0, 20.0)))
            grad = X_mat.T @ (probs - T) / N

            # Hessian: H = 1/N * X^T S X, where S = diag(p * (1 - p))
            s_diag = probs * (1.0 - probs) + 1e-4
            H = (X_mat.T * s_diag) @ X_mat / N + 1e-4 * np.eye(d + 1)

            delta = np.linalg.solve(H, grad)
            w -= delta

            if np.linalg.norm(delta) < self.tol:
                break

        self.coef_ = w
        z = X_mat @ w
        p_final = 1.0 / (1.0 + np.exp(- np.clip(z, -20.0, 20.0)))
        return np.clip(p_final, 0.01, 0.99)


class InverseProbabilityWeighting:
    r"""
    Hajek-Normalized Inverse Probability Weighting (IPW) Average Treatment Effect Estimator.
    Guarantees finite-sample weight normalization across treatment groups.
    """

    @staticmethod
    def estimate_ate(T: np.ndarray, Y: np.ndarray, propensity_scores: np.ndarray) -> float:
        e = np.clip(propensity_scores, 0.02, 0.98)
        w1 = T / e
        w0 = (1.0 - T) / (1.0 - e)

        mu1_hat = np.sum(w1 * Y) / (np.sum(w1) + 1e-12)
        mu0_hat = np.sum(w0 * Y) / (np.sum(w0) + 1e-12)

        ate = float(mu1_hat - mu0_hat)
        return ate


class DoublyRobustEstimator:
    """
    Neyman-Orthogonal Doubly Robust Treatment Effect Estimator.
    Consistently recovers ATE if either the propensity score OR the outcome regression is correctly specified.
    """

    @staticmethod
    def estimate_ate(
        X: np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        propensity_scores: np.ndarray,
    ) -> float:
        N = len(T)
        e = np.clip(propensity_scores, 0.02, 0.98)
        X_mat = np.column_stack([np.ones(N), X])

        # Fit outcome models mu_1(X) and mu_0(X)
        mask1 = (T == 1)
        mask0 = (T == 0)

        beta1 = np.linalg.lstsq(X_mat[mask1], Y[mask1], rcond=None)[0]
        beta0 = np.linalg.lstsq(X_mat[mask0], Y[mask0], rcond=None)[0]

        mu1 = X_mat @ beta1
        mu0 = X_mat @ beta0

        # Doubly robust pseudo-outcomes
        gamma1 = mu1 + (T * (Y - mu1)) / e
        gamma0 = mu0 + ((1.0 - T) * (Y - mu0)) / (1.0 - e)

        ate = float(np.mean(gamma1 - gamma0))
        return ate
