# MLOps & Production Systems: Distribution Drift, Quantization & Model Distillation

This module covers runtime monitoring, empirical distribution drift metrics, and hardware-efficient model compression algorithms.

---

## 1. Population Stability Index (PSI)

Quantifies the shift between reference baseline training distributions $P$ and live inference production streams $Q$ across $B$ equal-frequency quantile buckets:
$$\text{PSI} = \sum_{b=1}^B (P_b - Q_b) \times \ln\left( \frac{P_b}{Q_b} \right)$$
* $\text{PSI} < 0.1$: Distribution is stationary; no action required.
* $0.1 \le \text{PSI} < 0.2$: Moderate distribution drift; schedule automated re-training.
* $\text{PSI} \ge 0.2$: Critical distribution shift; trigger immediate model alerting & rollback.

---

## 2. Uniform Int8 Post-Training Quantization (PTQ)

Maps continuous 32-bit floating point weights $x \in [\beta, \alpha]$ to 8-bit signed integers $q \in [-128, 127]$:
$$q = \operatorname{clip}\left( \left\lfloor \frac{x}{S} \right\rceil + Z, -128, 127 \right), \quad S = \frac{\alpha - \beta}{q_{\max} - q_{\min}}, \quad Z = \left\lfloor - \frac{\beta}{S} \right\rceil + q_{\min}$$
Dequantization reconstructs values with minimal quantization noise:
$$\hat{x} = (q - Z) \cdot S$$

---

## 3. Dark Knowledge Distillation (Hinton et al.)

Transfers representation capacity from a large teacher ensemble $z_t$ into a compact student model $z_s$ using softened temperature-scaled softmax distributions $p_i(T) = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$:
$$\mathcal{L}_{\text{KD}} = \alpha T^2 D_{\text{KL}}\left( \sigma\left(\frac{z_s}{T}\right) \,\Big\|\, \sigma\left(\frac{z_t}{T}\right) \right) + (1 - \alpha) \mathcal{L}_{\text{CE}}(\sigma(z_s), y)$$
