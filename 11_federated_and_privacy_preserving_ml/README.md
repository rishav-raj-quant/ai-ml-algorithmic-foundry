# Federated Learning & Privacy-Preserving ML: DP-SGD, FedProx & Secure MPC

This module provides the theoretical foundations and implementation codebases for distributed optimization and provable cryptographic/statistical privacy.

---

## 1. Differential Privacy & The Gaussian Mechanism

A randomized mechanism $\mathcal{M}$ satisfies $(\epsilon, \delta)$-Differential Privacy if for any neighboring datasets $D \sim D'$ and all $S \subseteq \text{Range}(\mathcal{M})$:
$$P(\mathcal{M}(D) \in S) \le e^\epsilon P(\mathcal{M}(D') \in S) + \delta$$

### Differentially Private SGD (DP-SGD)
1. **Per-Sample Clipping**: Limits the $\ell_2$ sensitivity of individual sample gradients:
   $$\bar{g}_t(x_i) = g_t(x_i) / \max\left( 1, \frac{\|g_t(x_i)\|_2}{C} \right)$$
2. **Noise Injection**:
   $$\tilde{g}_t = \frac{1}{B} \left( \sum_{i=1}^B \bar{g}_t(x_i) + \mathcal{N}\left( 0, \sigma^2 C^2 I \right) \right)$$

---

## 2. Federated Optimization: FedAvg & FedProx

### Non-IID Client Drift in FedAvg
In standard FedAvg, clients optimize local empirical objectives $F_k(w) = \frac{1}{n_k} \sum_{i=1}^{n_k} \ell_i(w)$. When data distributions $P_k(X, Y)$ diverge significantly, local models drift towards inconsistent client optima.

### FedProx Proximal Regularization
FedProx stabilizes local training by adding a quadratic proximal penalty anchoring parameters to the global server snapshot $w_t$:
$$\min_w h_k(w; w_t) = F_k(w) + \frac{\mu}{2} \|w - w_t\|_2^2$$
guaranteeing asymptotic convergence under arbitrary non-IID heterogeneity and partial client participation.

---

## 3. Cryptographic Zero-Sum Secure Aggregation

Each pair of participating clients $(u, v)$ generates a shared pseudo-random seed $s_{uv}$.
Client $u$ obfuscates its private vector $x_u$:
$$y_u = x_u + \sum_{v > u} s_{uv} - \sum_{v < u} s_{vu}$$
The central server computes the aggregate:
$$\sum_u y_u = \sum_u x_u + \sum_u \left( \sum_{v > u} s_{uv} - \sum_{v < u} s_{vu} \right) = \sum_u x_u$$
The server observes only the global sum, gaining zero information about any individual client's private gradient updates.
