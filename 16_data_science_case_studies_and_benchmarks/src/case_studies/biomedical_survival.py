r"""
Biomedical Survival Analysis & Right-Censoring: Cox Proportional Hazards Model.

Formulations:
- Hazard Function:
    \lambda(t | X) = \lambda_0(t) \exp(X \beta)
- Cox Partial Log-Likelihood:
    \ell(\beta) = \sum_{i: \delta_i = 1} \left( X_i \beta - \ln \sum_{j \in \mathcal{R}(T_i)} \exp(X_j \beta) \right)
- Breslow Baseline Cumulative Hazard:
    \hat{\Lambda}_0(t) = \sum_{t_i \le t, \delta_i = 1} \frac{1}{\sum_{j \in \mathcal{R}(t_i)} \exp(X_j \hat{\beta})}
"""

from typing import Optional, Tuple
import numpy as np


class CoxProportionalHazards:
    """Semi-Parametric Cox Proportional Hazards Regression for Censored Time-to-Event Survival Data."""

    def __init__(self, max_iter: int = 50, tol: float = 1e-6, l2_reg: float = 1e-3) -> None:
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.reg = float(l2_reg)
        self.coef_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, durations: np.ndarray, events: np.ndarray) -> "CoxProportionalHazards":
        """
        X: covariate matrix (N, d)
        durations: observed time-to-event or censoring time (N,)
        events: binary indicator (1 = uncensored event occurred, 0 = right-censored)
        """
        N, d = X.shape
        # Sort descending by duration time
        order = np.argsort(- durations)
        X_s = X[order]
        dur_s = durations[order]
        ev_s = events[order]

        beta = np.zeros(d, dtype=np.float64)

        for _ in range(self.max_iter):
            risk_scores = np.exp(X_s @ beta) # (N,)
            # Cumulative risk sum for risk set R(t_i): sum_{j >= i} risk_scores[j]
            # Since sorted descending, risk set for item i contains all items j with duration >= duration[i],
            # which is indices from 0 up to i (or if sorted descending, indices 0..i in reverse)
            # Let's compute exact cumulative sum:
            cum_risk = np.cumsum(risk_scores) # cum_risk[i] = sum_{j <= i} exp(X_j beta) where dur_j >= dur_i

            # Gradient and Hessian of Cox partial log-likelihood
            grad = np.zeros(d)
            hess = np.zeros((d, d))

            cum_X_risk = np.cumsum(X_s * risk_scores[:, None], axis=0)

            for i in range(N):
                if ev_s[i] == 1:
                    sum_r = cum_risk[i]
                    sum_xr = cum_X_risk[i]
                    mean_x = sum_xr / (sum_r + 1e-12)

                    grad += X_s[i] - mean_x

                    # Hessian term: E[X X^T] - E[X] E[X]^T
                    weighted_xx = np.zeros((d, d))
                    for j in range(i + 1):
                        weighted_xx += risk_scores[j] * np.outer(X_s[j], X_s[j])
                    var_x = (weighted_xx / (sum_r + 1e-12)) - np.outer(mean_x, mean_x)
                    hess -= var_x

            # Regularization
            grad -= self.reg * beta
            hess -= self.reg * np.eye(d)

            try:
                delta = np.linalg.solve(- hess, grad)
            except np.linalg.LinAlgError:
                delta = 0.01 * grad

            beta += delta
            if np.linalg.norm(delta) < self.tol:
                break

        self.coef_ = beta
        return self

    def predict_log_hazard_ratio(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model is not fitted.")
        return X @ self.coef_

    def predict_relative_risk(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_hazard_ratio(X))
