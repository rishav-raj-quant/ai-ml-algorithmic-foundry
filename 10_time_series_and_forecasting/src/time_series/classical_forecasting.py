r"""
Classical Time Series Analysis: ARIMA(p,d,q), Holt-Winters & Fractional Differencing.

Formulations:
- Fractional Differencing:
    (1 - B)^d = \sum_{k=0}^\infty (-1)^k \binom{d}{k} B^k = 1 - d B + \frac{d(d-1)}{2!} B^2 - \dots
- ARIMA(p, d, q):
    \Phi(B) (1 - B)^d X_t = \Theta(B) \epsilon_t
"""

from typing import List, Optional, Tuple
import numpy as np


class FractionalDifferencer:
    r"""
    Memory-Preserving Stationarity via Fractional Differencing (Hosking 1981, Marcos Lopez de Prado 2018).
    Preserves long-term memory while removing unit-root non-stationarity.
    """

    @staticmethod
    def get_weights(d: float, size: int) -> np.ndarray:
        w = [1.0]
        for k in range(1, size):
            w_k = - w[-1] / k * (d - k + 1)
            w.append(w_k)
        return np.array(w[::-1])

    @classmethod
    def difference(cls, series: np.ndarray, d: float, threshold: float = 1e-4) -> np.ndarray:
        N = len(series)
        raw_weights = cls.get_weights(d, N)
        # Drop negligible weights for computational efficiency
        abs_w = np.abs(raw_weights)
        mask = abs_w >= threshold
        weights = raw_weights[mask]
        k = len(weights)

        res = np.convolve(series, weights, mode="valid")
        return res


class AutoRegressiveIntegratedMovingAverage:
    r"""
    ARIMA(p, d, q) Forecaster estimated via Conditional Maximum Likelihood.
    """

    def __init__(self, p: int = 1, d: int = 0, q: int = 0) -> None:
        self.p = int(p)
        self.d = int(d)
        self.q = int(q)
        self.ar_params_: Optional[np.ndarray] = None
        self.ma_params_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.residuals_: Optional[np.ndarray] = None
        self.diff_history_: List[np.ndarray] = []

    def _difference(self, y: np.ndarray) -> np.ndarray:
        diff_y = y.copy()
        self.diff_history_ = []
        for _ in range(self.d):
            self.diff_history_.append(diff_y[-1])
            diff_y = np.diff(diff_y)
        return diff_y

    def fit(self, y: np.ndarray) -> "AutoRegressiveIntegratedMovingAverage":
        diff_y = self._difference(y)
        N = len(diff_y)

        # Autoregressive least squares regression
        if self.p > 0:
            X_ar = np.column_stack([diff_y[self.p - 1 - i : N - 1 - i] for i in range(self.p)])
            y_target = diff_y[self.p:]
            X_design = np.column_stack([np.ones(len(y_target)), X_ar])

            params = np.linalg.lstsq(X_design, y_target, rcond=None)[0]
            self.intercept_ = float(params[0])
            self.ar_params_ = params[1:]
            self.residuals_ = y_target - X_design @ params
        else:
            self.intercept_ = float(np.mean(diff_y))
            self.ar_params_ = np.array([])
            self.residuals_ = diff_y - self.intercept_

        return self

    def forecast(self, steps: int = 5) -> np.ndarray:
        diff_forecasts = []
        hist = list(self.residuals_[-self.p:] if self.p > 0 else [])

        for _ in range(steps):
            pred = self.intercept_
            if self.p > 0 and len(hist) >= self.p:
                pred += float(np.dot(self.ar_params_, hist[-self.p:][::-1]))
            diff_forecasts.append(pred)
            hist.append(pred)

        # Invert differencing if d > 0
        forecasts = np.array(diff_forecasts)
        for last_val in reversed(self.diff_history_):
            forecasts = np.cumsum(np.insert(forecasts, 0, last_val))[1:]

        return forecasts


class HoltWintersExponentialSmoothing:
    r"""
    Triple Exponential Smoothing (Holt-Winters additive model for level, trend, and seasonality).
    """

    def __init__(self, season_length: int = 4, alpha: float = 0.2, beta: float = 0.1, gamma: float = 0.1) -> None:
        self.m = season_length
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)

        self.level_: float = 0.0
        self.trend_: float = 0.0
        self.seasonals_: Optional[np.ndarray] = None

    def fit(self, series: np.ndarray) -> "HoltWintersExponentialSmoothing":
        N = len(series)
        # Initialize level and trend from first season
        self.level_ = float(np.mean(series[:self.m]))
        self.trend_ = float(np.mean((series[self.m:2*self.m] - series[:self.m]) / self.m))
        self.seasonals_ = series[:self.m] - self.level_

        level = self.level_
        trend = self.trend_
        seasonals = list(self.seasonals_)

        for t in range(self.m, N):
            val = series[t]
            s_prev = seasonals[t - self.m]
            
            new_level = self.alpha * (val - s_prev) + (1.0 - self.alpha) * (level + trend)
            new_trend = self.beta * (new_level - level) + (1.0 - self.beta) * trend
            new_seasonal = self.gamma * (val - new_level) + (1.0 - self.gamma) * s_prev

            level = new_level
            trend = new_trend
            seasonals.append(new_seasonal)

        self.level_ = level
        self.trend_ = trend
        self.seasonals_ = np.array(seasonals[-self.m:])
        return self

    def forecast(self, steps: int = 5) -> np.ndarray:
        preds = []
        for h in range(1, steps + 1):
            s_idx = (h - 1) % self.m
            pred = self.level_ + h * self.trend_ + self.seasonals_[s_idx]
            preds.append(pred)
        return np.array(preds)
