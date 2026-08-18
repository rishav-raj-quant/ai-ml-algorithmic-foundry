# Unsupervised Learning: Spectral Geometry, Manifold Embeddings & Density Estimation

This module details the mathematical mechanisms governing linear and non-linear manifold learning, Gaussian mixtures, and spectral graph partitioning.

---

## 1. Dimensionality Reduction & Information Geometry

### Principal Component Analysis (PCA)
Maximizes variance of orthogonal linear projections $z = X v$ subject to $\|v\|_2 = 1$:
$$\max_v v^T \Sigma v \quad \text{s.t.} \quad v^T v = 1 \implies \Sigma v = \lambda v$$

### Exact t-SNE (t-Distributed Stochastic Neighbor Embedding)
Given high-dimensional joint probabilities $p_{ij} = \frac{p_{j|i} + p_{i|j}}{2n}$ where $p_{j|i} = \frac{\exp(-\|x_i - x_j\|^2 / 2\sigma_i^2)}{\sum_{k \neq i} \exp(-\|x_i - x_k\|^2 / 2\sigma_i^2)}$, low-dimensional coordinates $y_i$ minimize the Kullback-Leibler divergence:
$$KL(P \| Q) = \sum_i \sum_j p_{ij} \log \frac{p_{ij}}{q_{ij}}$$
under the Cauchy/Student-t kernel $q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{k \neq l} (1 + \|y_k - y_l\|^2)^{-1}}$, with analytical gradient:
$$\frac{\partial KL}{\partial y_i} = 4 \sum_j (p_{ij} - q_{ij}) (1 + \|y_i - y_j\|^2)^{-1} (y_i - y_j)$$

---

## 2. Gaussian Mixture Models & Expectation-Maximization

### The EM Algorithm
Maximizes the incomplete log-likelihood $\log p(X | \theta) = \sum_{i=1}^n \log \left( \sum_{k=1}^K \pi_k \mathcal{N}(x_i | \mu_k, \Sigma_k) \right)$.
* **Expectation Step (E-step)**:
  $$\gamma_{ik} = \frac{\pi_k \mathcal{N}(x_i | \mu_k, \Sigma_k)}{\sum_{j=1}^K \pi_j \mathcal{N}(x_i | \mu_j, \Sigma_j)}$$
* **Maximization Step (M-step)**:
  $$N_k = \sum_{i=1}^n \gamma_{ik}, \quad \mu_k = \frac{1}{N_k} \sum_{i=1}^n \gamma_{ik} x_i, \quad \Sigma_k = \frac{1}{N_k} \sum_{i=1}^n \gamma_{ik} (x_i - \mu_k)(x_i - \mu_k)^T, \quad \pi_k = \frac{N_k}{n}$$
