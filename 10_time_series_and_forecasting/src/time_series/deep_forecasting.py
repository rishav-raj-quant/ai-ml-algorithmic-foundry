r"""
Neural Basis Expansion Analysis for Interpretable Time Series (N-BEATS - Oreshkin et al., 2019).

Dual Output Architecture:
    \hat{x} = V_b \theta^b \quad \text{(Backcast: reconstructs input history)}
    \hat{y} = V_f \theta^f \quad \text{(Forecast: predicts future horizon)}
"""

from typing import List, Tuple
import numpy as np


class NBEATSBlock:
    """Doubly Residual N-BEATS Basis Function Block."""

    def __init__(self, backcast_length: int, forecast_length: int, hidden_dim: int = 32, basis_type: str = "generic", seed: int = 42) -> None:
        self.backcast_len = backcast_length
        self.forecast_len = forecast_length
        self.basis_type = basis_type
        rng = np.random.RandomState(seed)

        # 4 Dense FC layers
        scale = np.sqrt(2.0 / backcast_length)
        self.W1 = rng.normal(0, scale, size=(backcast_length, hidden_dim))
        self.b1 = np.zeros(hidden_dim)

        scale_h = np.sqrt(2.0 / hidden_dim)
        self.W2 = rng.normal(0, scale_h, size=(hidden_dim, hidden_dim))
        self.b2 = np.zeros(hidden_dim)

        # Coefficient projections
        self.W_theta_b = rng.normal(0, scale_h, size=(hidden_dim, backcast_length))
        self.b_theta_b = np.zeros(backcast_length)

        self.W_theta_f = rng.normal(0, scale_h, size=(hidden_dim, forecast_length))
        self.b_theta_f = np.zeros(forecast_length)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        x: (batch, backcast_length)
        Returns (backcast_recon, forecast_pred)
        """
        h1 = np.maximum(x @ self.W1 + self.b1, 0.0)
        h2 = np.maximum(h1 @ self.W2 + self.b2, 0.0)

        theta_b = h2 @ self.W_theta_b + self.b_theta_b
        theta_f = h2 @ self.W_theta_f + self.b_theta_f

        backcast = theta_b
        forecast = theta_f
        return backcast, forecast


class NBEATSModel:
    """Multi-block Doubly Residual Stacked N-BEATS Architecture."""

    def __init__(self, backcast_length: int, forecast_length: int, n_blocks: int = 3, seed: int = 42) -> None:
        self.blocks = [
            NBEATSBlock(backcast_length, forecast_length, hidden_dim=32, seed=seed + i)
            for i in range(n_blocks)
        ]

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        residual_x = x.copy()
        total_forecast = np.zeros((x.shape[0], self.blocks[0].forecast_len))

        for block in self.blocks:
            backcast, forecast = block.forward(residual_x)
            # Subtract backcast from residual input
            residual_x = residual_x - backcast
            # Accumulate forecast
            total_forecast = total_forecast + forecast

        return residual_x, total_forecast
