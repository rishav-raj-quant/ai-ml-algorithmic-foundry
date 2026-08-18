# Time Series & State-Space Systems: Wold Decomposition, Kalman Filtering & Deep Forecasting

This module details theoretical principles and first-principles algorithms for non-stationary time series, state-space estimators, and neural basis expansions.

---

## 1. Memory-Preserving Fractional Differencing

Standard integer differencing $(d = 1)$ completely removes long-term temporal memory. Fractional differencing applies the binomial series expansion for real-valued $d \in (0, 1)$:
$$(1 - B)^d = \sum_{k=0}^\infty (-1)^k \binom{d}{k} B^k = 1 - d B + \frac{d(d-1)}{2!} B^2 - \frac{d(d-1)(d-2)}{3!} B^3 + \dots$$
achieving stationarity while preserving maximal multi-horizon predictive information.

---

## 2. Linear Gaussian State-Space & The Kalman Filter

For the linear stochastic state-space system:
$$x_t = F x_{t-1} + w_t, \quad w_t \sim \mathcal{N}(0, Q)$$
$$y_t = H x_t + v_t, \quad v_t \sim \mathcal{N}(0, R)$$
The optimal Bayesian estimator alternates between:
* **Time Update (A Priori)**:
  $$\hat{x}_{t|t-1} = F \hat{x}_{t-1|t-1}, \quad P_{t|t-1} = F P_{t-1|t-1} F^T + Q$$
* **Measurement Update (A Posteriori)**:
  $$K_t = P_{t|t-1} H^T (H P_{t|t-1} H^T + R)^{-1}$$
  $$\hat{x}_{t|t} = \hat{x}_{t|t-1} + K_t (y_t - H \hat{x}_{t|t-1}), \quad P_{t|t} = (I - K_t H) P_{t|t-1}$$

---

## 3. Deep Neural Basis Expansion (N-BEATS)

N-BEATS cascades doubly residual basis function blocks:
1. Input $x_l$ is mapped through non-linear multi-layer representations.
2. The block computes both a **Backcast** $\hat{x}_l = V_b \theta^b$ and a **Forecast** $\hat{y}_l = V_f \theta^f$.
3. Backcast is subtracted from input residual $x_{l+1} = x_l - \hat{x}_l$, while forecasts accumulate hierarchically $\hat{y} = \sum_l \hat{y}_l$.
