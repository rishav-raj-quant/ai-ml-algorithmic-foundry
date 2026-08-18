# Statistical Evaluation & Verification: Hypothesis Testing, Calibration & Purged Resampling

This module covers the statistical theory of model diagnostics, multiple comparison corrections, probability calibration, and financial cross-validation.

---

## 1. Benjamini-Hochberg False Discovery Rate (FDR)

Controls the expected proportion of false discoveries $E[V / R] \le Q$ when performing $m$ simultaneous hypothesis tests:
$$q_{(i)} = \min_{j \ge i} \left\{ \min\left( 1, \frac{m}{j} P_{(j)} \right) \right\}$$
where $P_{(1)} \le P_{(2)} \le \dots \le P_{(m)}$ are ordered $p$-values.

---

## 2. Expected Calibration Error (ECE)

Partitions model probability predictions into $M$ equally spaced confidence bins $B_m = (\frac{m-1}{M}, \frac{m}{M}]$:
$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
where $\text{acc}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \mathbf{1}(y_i = \hat{y}_i)$ and $\text{conf}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \hat{p}_i$.

---

## 3. Purged & Embargoed Cross-Validation (Lopez de Prado)

Addresses the fundamental flaw in standard $K$-Fold cross-validation when applied to overlapping time-series labels:
1. **Purging**: Removes training sample indices whose outcome horizon $[t_{i, \text{start}}, t_{i, \text{end}}]$ overlaps with any test sample prediction timestamp.
2. **Embargo**: Adds an explicit post-test buffer $h_{\text{embargo}} = \lceil \alpha N \rceil$ to extinguish autoregressive memory contamination.
