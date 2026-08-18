r"""
Unit Tests for 10_time_series_and_forecasting suite.
"""

import numpy as np
import pytest

from time_series.classical_forecasting import AutoRegressiveIntegratedMovingAverage, HoltWintersExponentialSmoothing, FractionalDifferencer
from time_series.spectral_state_space import LinearKalmanFilter, SequentialMonteCarloParticleFilter
from time_series.deep_forecasting import NBEATSBlock, NBEATSModel


def test_fractional_differencing():
    # Linear trend series
    series = np.arange(100, dtype=float)
    # d = 0.5 fractional differencing
    frac_diff = FractionalDifferencer.difference(series, d=0.5)
    assert len(frac_diff) > 0
    assert not np.isnan(frac_diff).any()


def test_arima_and_holt_winters():
    rng = np.random.RandomState(42)
    # AR(1) process: x_t = 0.7 x_{t-1} + e_t
    N = 100
    x = np.zeros(N)
    for t in range(1, N):
        x[t] = 0.7 * x[t - 1] + rng.normal(0, 0.1)

    arima = AutoRegressiveIntegratedMovingAverage(p=1, d=0, q=0).fit(x)
    assert np.isclose(arima.ar_params_[0], 0.7, atol=0.15)
    forecasts = arima.forecast(steps=5)
    assert len(forecasts) == 5

    # Seasonal series
    t = np.arange(40)
    seasonal_data = 10.0 + 0.2 * t + 3.0 * np.sin(2 * np.pi * t / 4)
    hw = HoltWintersExponentialSmoothing(season_length=4).fit(seasonal_data)
    hw_forecasts = hw.forecast(steps=4)
    assert len(hw_forecasts) == 4


def test_kalman_and_particle_filters():
    # 1D Random walk tracking
    F = np.array([[1.0]])
    H = np.array([[1.0]])
    Q = np.array([[0.01]])
    R = np.array([[0.1]])
    x0 = np.array([0.0])
    P0 = np.array([[1.0]])

    kf = LinearKalmanFilter(F, H, Q, R, x0, P0)
    true_states = np.cumsum(np.random.normal(0, 0.1, size=20))
    noisy_obs = true_states + np.random.normal(0, 0.3, size=20)

    filtered = kf.filter_sequence(noisy_obs[:, None])
    assert filtered.shape == (20, 1)

    pf = SequentialMonteCarloParticleFilter(n_particles=100)
    pf_est = pf.step(np.array([1.5]))
    assert pf_est.shape == (1,)


def test_nbeats_forecasting_model():
    model = NBEATSModel(backcast_length=12, forecast_length=4, n_blocks=2, seed=42)
    x = np.random.normal(0, 1, size=(5, 12))
    residual, forecast = model.forward(x)
    assert residual.shape == (5, 12)
    assert forecast.shape == (5, 4)
