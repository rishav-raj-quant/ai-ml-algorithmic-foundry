# Data Engineering & Feature Store: Streaming Sketches, MICE Imputation & Anomaly Detection

This module provides first-principles implementations of streaming algorithms, robust feature transformations, and unsupervised outlier detection.

---

## 1. Streaming Probabilistic Data Structures

### Count-Min Sketch
Approximates frequency queries under $O(\frac{1}{\epsilon} \ln \frac{1}{\delta})$ space bounds using $d = \lceil \ln(1/\delta) \rceil$ independent pairwise 2-universal hash functions:
$$\hat{a}_i = \min_{j=1 \dots d} C[j, h_j(i)]$$

### HyperLogLog (HLL) Cardinality Estimation
Estimates distinct items in a single pass with standard error $\sigma \approx 1.04 / \sqrt{m}$ via normalized harmonic mean aggregation of register max leading zero positions:
$$E = \alpha_m m^2 \left( \sum_{j=1}^m 2^{-M[j]} \right)^{-1}$$

---

## 2. Out-of-Fold Smoothed Target Encoding

Eliminates target leakage while encoding high-cardinality categorical variables via cross-validated Empirical Bayes shrinkage:
$$S_i = \lambda(n_i) \bar{y}_i + (1 - \lambda(n_i)) \bar{y}_{\text{global}}, \quad \lambda(n_i) = \frac{n_i}{n_i + \text{smoothing}}$$

---

## 3. Isolation Forest (iForest) Anomaly Detection

Recursively partitions data points via random orthogonal hyperplanes. Anomalous instances are isolated significantly closer to the tree root, yielding path lengths $h(x) \ll c(n)$:
$$s(x, n) = 2^{-\frac{\mathbb{E}[h(x)]}{c(n)}}, \quad c(n) = 2 \ln(n - 1) + 0.5772156649 - \frac{2(n-1)}{n}$$
