r"""
Linear and Generalized Linear Models: OLS, Ridge, Coordinate Descent Lasso & Logistic Regression.

Mathematical Formulations:
- OLS: \hat{\beta} = (X^T X)^{-1} X^T y
- Ridge: \hat{\beta} = (X^T X + \lambda I)^{-1} X^T y
- Lasso: Coordinate update \beta_j \leftarrow \frac{S( \rho_j, \lambda )}{z_j}, \quad S(z, \gamma) = \text{sign}(z) \max(|z| - \gamma, 0)
- Logistic Regression: \min_\beta -\frac{1}{n} \sum [ y_i \log(\sigma(x_i^T \beta)) + (1-y_i) \log(1 - \sigma(x_i^T \beta)) ]
"""

from typing import Optional, Tuple
import numpy as np


class LinearRegressionOLS:
    """Ordinary Least Squares Regression via exact Normal Equations."""

    def __init__(self, fit_intercept: bool = True) -> None:
        self.fit_intercept = fit_intercept
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionOLS":
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_mat.shape

        if self.fit_intercept:
            X_design = np.hstack([np.ones((n, 1)), X_mat])
        else:
            X_design = X_mat

        # Normal Equations: (X^T X)^{-1} X^T y
        try:
            beta = np.linalg.solve(X_design.T @ X_design, X_design.T @ y_vec)
        except np.linalg.LinAlgError:
            beta = np.linalg.pinv(X_design) @ y_vec

        if self.fit_intercept:
            self.intercept_ = float(beta[0])
            self.coef_ = beta[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = beta

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model is not fitted.")
        return X @ self.coef_ + self.intercept_


class RidgeRegression:
    """Tikhonov L2-Regularized Linear Regression."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True) -> None:
        self.alpha = float(alpha)
        self.fit_intercept = fit_intercept
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_mat.shape

        if self.fit_intercept:
            x_mean = np.mean(X_mat, axis=0)
            y_mean = float(np.mean(y_vec))
            X_centered = X_mat - x_mean
            y_centered = y_vec - y_mean
        else:
            x_mean = np.zeros(d)
            y_mean = 0.0
            X_centered = X_mat
            y_centered = y_vec

        # (X^T X + alpha * I)^{-1} X^T y
        A = X_centered.T @ X_centered + self.alpha * np.eye(d)
        b = X_centered.T @ y_centered
        self.coef_ = np.linalg.solve(A, b)

        if self.fit_intercept:
            self.intercept_ = y_mean - float(np.dot(x_mean, self.coef_))
        else:
            self.intercept_ = 0.0

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model is not fitted.")
        return X @ self.coef_ + self.intercept_


class LassoCoordinateDescent:
    r"""
    L1-Regularized Linear Regression via exact cyclical Coordinate Descent.
    
    Implements soft-thresholding operator S(z, gamma):
        S(z, \gamma) = \text{sign}(z) \max(|z| - \gamma, 0)
    """

    def __init__(self, alpha: float = 0.1, max_iter: int = 1000, tol: float = 1e-5, fit_intercept: bool = True) -> None:
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.fit_intercept = fit_intercept
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    @staticmethod
    def soft_threshold(z: float, gamma: float) -> float:
        if z > gamma:
            return z - gamma
        elif z < -gamma:
            return z + gamma
        else:
            return 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LassoCoordinateDescent":
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_mat.shape

        if self.fit_intercept:
            x_mean = np.mean(X_mat, axis=0)
            y_mean = float(np.mean(y_vec))
            X_c = X_mat - x_mean
            y_c = y_vec - y_mean
        else:
            x_mean = np.zeros(d)
            y_mean = 0.0
            X_c = X_mat
            y_c = y_vec

        # Precompute column squared norms: z_j = ||X_{:, j}||^2
        z = np.sum(X_c ** 2, axis=0)
        z = np.where(z < 1e-12, 1e-12, z)

        beta = np.zeros(d, dtype=np.float64)
        # Residual vector: r = y - X beta
        r = y_c.copy()

        for iteration in range(self.max_iter):
            max_change = 0.0
            for j in range(d):
                old_beta_j = beta[j]
                # Partial residual without feature j: rho_j = X_{:, j}^T (r + X_{:, j} beta_j)
                rho_j = float(np.dot(X_c[:, j], r)) + z[j] * old_beta_j

                # Soft threshold update
                new_beta_j = self.soft_threshold(rho_j, self.alpha * n) / z[j]
                beta[j] = new_beta_j

                # Update residual: r <- r - X_{:, j} * (new_beta_j - old_beta_j)
                delta = new_beta_j - old_beta_j
                if abs(delta) > 0:
                    r -= X_c[:, j] * delta

                max_change = max(max_change, abs(delta))

            if max_change < self.tol:
                break

        self.coef_ = beta
        if self.fit_intercept:
            self.intercept_ = y_mean - float(np.dot(x_mean, self.coef_))
        else:
            self.intercept_ = 0.0

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model is not fitted.")
        return X @ self.coef_ + self.intercept_


class LogisticRegression:
    """
    Binary Logistic Regression with L2 Regularization & Newton-Raphson / IRLS optimization.
    """

    def __init__(self, l2_reg: float = 1.0, max_iter: int = 100, tol: float = 1e-6, lr: float = 0.1) -> None:
        self.l2_reg = float(l2_reg)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.lr = float(lr)
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(- np.clip(z, -30.0, 30.0)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        X_mat = np.asarray(X, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_mat.shape

        X_design = np.hstack([np.ones((n, 1)), X_mat])
        w = np.zeros(d + 1, dtype=np.float64)

        for _ in range(self.max_iter):
            p = self._sigmoid(X_design @ w)
            # Gradient: 1/n * X^T (p - y) + l2 * w (excluding intercept penalty)
            grad = (1.0 / n) * (X_design.T @ (p - y_vec))
            grad[1:] += (self.l2_reg / n) * w[1:]

            # Hessian: 1/n * X^T W X + l2 * I
            # W_diag = p * (1 - p)
            W_diag = p * (1.0 - p)
            H = (1.0 / n) * (X_design.T @ (W_diag[:, None] * X_design))
            H[1:, 1:] += (self.l2_reg / n) * np.eye(d)

            try:
                delta_w = np.linalg.solve(H + 1e-6 * np.eye(d + 1), grad)
            except np.linalg.LinAlgError:
                delta_w = self.lr * grad

            w_next = w - delta_w
            if np.max(np.abs(w_next - w)) < self.tol:
                w = w_next
                break
            w = w_next

        self.intercept_ = float(w[0])
        self.coef_ = w[1:]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model is not fitted.")
        p1 = self._sigmoid(X @ self.coef_ + self.intercept_)
        return np.stack([1.0 - p1, p1], axis=1)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)
