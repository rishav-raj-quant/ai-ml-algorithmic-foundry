r"""
State-Space Models: Kalman Filter & Sequential Monte Carlo (Particle Filtering).

Kalman Filter Equations:
- Predict Step:
    \hat{x}_{t|t-1} = F \hat{x}_{t-1|t-1}
    P_{t|t-1} = F P_{t-1|t-1} F^T + Q
- Update Step:
    K_t = P_{t|t-1} H^T (H P_{t|t-1} H^T + R)^{-1}
    \hat{x}_{t|t} = \hat{x}_{t|t-1} + K_t (y_t - H \hat{x}_{t|t-1})
    P_{t|t} = (I - K_t H) P_{t|t-1}
"""

from typing import Callable, Optional, Tuple
import numpy as np


class LinearKalmanFilter:
    """Discrete Linear Gaussian Kalman Filter."""

    def __init__(
        self,
        transition_matrix: np.ndarray,   # F (dim_x, dim_x)
        observation_matrix: np.ndarray,  # H (dim_y, dim_x)
        process_noise_cov: np.ndarray,   # Q (dim_x, dim_x)
        measurement_noise_cov: np.ndarray, # R (dim_y, dim_y)
        initial_state: np.ndarray,       # x_0 (dim_x,)
        initial_covariance: np.ndarray,  # P_0 (dim_x, dim_x)
    ) -> None:
        self.F = np.asarray(transition_matrix, dtype=np.float64)
        self.H = np.asarray(observation_matrix, dtype=np.float64)
        self.Q = np.asarray(process_noise_cov, dtype=np.float64)
        self.R = np.asarray(measurement_noise_cov, dtype=np.float64)
        self.x = np.asarray(initial_state, dtype=np.float64)
        self.P = np.asarray(initial_covariance, dtype=np.float64)
        self.dim_x = self.x.shape[0]

    def predict(self) -> Tuple[np.ndarray, np.ndarray]:
        """Time update (prediction)."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x, self.P

    def update(self, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Measurement update."""
        y_obs = np.asarray(y, dtype=np.float64)
        # Innovation (residual)
        y_tilde = y_obs - self.H @ self.x
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        # Optimal Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Updated state and covariance
        self.x = self.x + K @ y_tilde
        I = np.eye(self.dim_x)
        self.P = (I - K @ self.H) @ self.P

        return self.x, self.P

    def filter_sequence(self, observations: np.ndarray) -> np.ndarray:
        """Filters an entire time series trajectory."""
        filtered_states = []
        for y_t in observations:
            self.predict()
            x_t, _ = self.update(y_t)
            filtered_states.append(x_t.copy())
        return np.array(filtered_states)


class SequentialMonteCarloParticleFilter:
    r"""
    Non-Linear Non-Gaussian Particle Filter with Sequential Importance Resampling (SIR / Bootstrap Filter).
    """

    def __init__(
        self,
        n_particles: int = 500,
        state_dim: int = 1,
        transition_fn: Optional[Callable[[np.ndarray, np.random.RandomState], np.ndarray]] = None,
        likelihood_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        seed: int = 42,
    ) -> None:
        self.n_p = int(n_particles)
        self.dim = int(state_dim)
        self.rng = np.random.RandomState(seed)
        self.transition_fn = transition_fn or (lambda x, rng: x + rng.normal(0, 0.5, size=x.shape))
        self.likelihood_fn = likelihood_fn or (lambda x, y: np.exp(-0.5 * (y - x)**2 / 0.5))

        # Initialize particles ~ N(0, 1) and uniform weights
        self.particles = self.rng.normal(0, 1, size=(self.n_p, self.dim))
        self.weights = np.full(self.n_p, 1.0 / self.n_p)

    def step(self, observation: np.ndarray) -> np.ndarray:
        """
        1. Propagate particles through stochastic dynamic transition
        2. Reweight particles via measurement likelihood
        3. Systematic Resampling
        """
        # 1. State transition
        self.particles = self.transition_fn(self.particles, self.rng)

        # 2. Measurement update
        lik = self.likelihood_fn(self.particles, observation)
        self.weights = self.weights * lik.ravel()
        self.weights /= (np.sum(self.weights) + 1e-12)

        # Estimate posterior state mean
        state_est = np.sum(self.particles * self.weights[:, None], axis=0)

        # 3. Resampling (if effective sample size N_eff < N/2)
        n_eff = 1.0 / np.sum(self.weights ** 2)
        if n_eff < self.n_p / 2.0:
            indices = self.rng.choice(self.n_p, size=self.n_p, p=self.weights)
            self.particles = self.particles[indices]
            self.weights = np.full(self.n_p, 1.0 / self.n_p)

        return state_est
