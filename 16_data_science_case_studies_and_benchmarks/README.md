# Applied Data Science Case Studies & Production Benchmarks

This module contains end-to-end industry implementations spanning quantitative finance, large-scale recommendations, and biomedical biostatistics.

---

## 1. High-Frequency Market Microstructure & VPIN

### Order Flow Toxicity & VPIN (Easley et al.)
Partitions trading activity into constant-volume information bars $V$ to remove intraday seasonal volume distortions:
$$\text{VPIN} = \frac{\sum_{\tau=1}^N |V_\tau^B - V_\tau^S|}{N \times V}$$
Measures the probability that informed institutional traders are executing against market-making liquidity providers.

---

## 2. Recommendation Systems: Matrix Factorization & Two-Tower Retrieval

### Implicit ALS Matrix Factorization
Optimizes user preferences $p_{ij} \in \{0, 1\}$ weighted by interaction confidence $c_{ij} = 1 + \alpha r_{ij}$:
$$\min_{u, v} \sum_{i, j} c_{ij} (p_{ij} - u_i^T v_j)^2 + \lambda \left( \sum_i \|u_i\|^2 + \sum_j \|v_j\|^2 \right)$$

### Two-Tower Deep Candidate Retrieval
Maps heterogeneous user and item feature representations into a shared metric embedding space:
$$\text{score}(u, i) = \langle \psi(x_u), \phi(x_i) \rangle$$
enabling sub-millisecond approximate nearest neighbor (ANN) retrieval over millions of candidates.

---

## 3. Biomedical Survival Analysis & Right-Censoring

### The Cox Proportional Hazards Model
Decomposes patient hazard rates into a non-parametric baseline hazard $\lambda_0(t)$ and parametric risk covariates:
$$\lambda(t | X) = \lambda_0(t) \exp(X \beta)$$
Optimized via Newton-Raphson on the **Cox Partial Log-Likelihood**:
$$\ell(\beta) = \sum_{i: \delta_i = 1} \left( X_i \beta - \ln \sum_{j \in \mathcal{R}(T_i)} \exp(X_j \beta) \right)$$
handling censored outcomes without parametric distribution assumptions on survival time.
