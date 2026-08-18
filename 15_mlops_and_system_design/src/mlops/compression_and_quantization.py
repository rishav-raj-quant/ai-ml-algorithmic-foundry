r"""
Model Compression & Optimization: Uniform Int8 Quantization, Magnitude Pruning & Knowledge Distillation.

Formulations:
- Affine Quantization:
    q = \text{clip}\left( \left\lfloor \frac{x}{S} \right\rceil + Z, -128, 127 \right), \quad S = \frac{\alpha - \beta}{q_{\max} - q_{\min}}, \quad Z = \left\lfloor - \frac{\beta}{S} \right\rceil + q_{\min}
- Knowledge Distillation Loss (Hinton et al., 2015):
    \mathcal{L}_{\text{KD}} = \alpha T^2 D_{\text{KL}}\left( \sigma(z_s / T) \,\|\, \sigma(z_t / T) \right) + (1 - \alpha) \mathcal{L}_{\text{CE}}(\sigma(z_s), y)
"""

from typing import Optional, Tuple
import numpy as np


class Int8Quantizer:
    """Uniform Asymmetric 8-Bit Integer (Int8) Quantizer and Dequantizer."""

    def __init__(self, q_min: int = -128, q_max: int = 127) -> None:
        self.q_min = int(q_min)
        self.q_max = int(q_max)
        self.scale_: float = 1.0
        self.zero_point_: int = 0

    def calibrate_and_quantize(self, float_tensor: np.ndarray) -> Tuple[np.ndarray, float, int]:
        """
        Calibrates scale S and zero-point Z over dynamic range [alpha, beta], then returns int8 tensor.
        """
        alpha = float(np.max(float_tensor))
        beta = float(np.min(float_tensor))

        # Avoid zero-range division
        if alpha == beta:
            alpha += 1e-5

        scale = (alpha - beta) / float(self.q_max - self.q_min)
        zero_point = int(np.round(- beta / scale) + self.q_min)
        zero_point = int(np.clip(zero_point, self.q_min, self.q_max))

        # Quantize: q = round(x / scale) + zero_point
        q_val = np.round(float_tensor / scale) + zero_point
        int8_tensor = np.clip(q_val, self.q_min, self.q_max).astype(np.int8)

        self.scale_ = scale
        self.zero_point_ = zero_point
        return int8_tensor, scale, zero_point

    def dequantize(self, int8_tensor: np.ndarray, scale: Optional[float] = None, zero_point: Optional[int] = None) -> np.ndarray:
        """Dequantizes: x_hat = (q - Z) * S."""
        s = scale or self.scale_
        z = zero_point if zero_point is not None else self.zero_point_
        return (int8_tensor.astype(float) - z) * s


class MagnitudePruner:
    """Unstructured Weight Pruning based on Absolute Weight Magnitude."""

    @staticmethod
    def prune_weights(weights: np.ndarray, target_sparsity: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prunes smallest |w_ij| to zero. Returns (pruned_weights, binary_mask).
        """
        w = weights.copy()
        k = int(np.floor(target_sparsity * w.size))
        if k <= 0:
            return w, np.ones_like(w, dtype=bool)

        # Threshold value at k-th percentile
        abs_w = np.abs(w)
        threshold = np.partition(abs_w.ravel(), k)[k]

        mask = abs_w >= threshold
        w[~mask] = 0.0
        return w, mask


class KnowledgeDistillationLoss:
    """Temperature-Scaled Knowledge Distillation Loss (Hinton et al., 2015)."""

    def __init__(self, temperature: float = 3.0, alpha: float = 0.7) -> None:
        self.T = float(temperature)
        self.alpha = float(alpha)

    def compute_loss(
        self,
        student_logits: np.ndarray,
        teacher_logits: np.ndarray,
        ground_truth: np.ndarray,
    ) -> float:
        # 1. Softened teacher & student probabilities at temperature T
        p_t = np.exp((teacher_logits - np.max(teacher_logits, axis=-1, keepdims=True)) / self.T)
        p_t /= np.sum(p_t, axis=-1, keepdims=True)

        p_s = np.exp((student_logits - np.max(student_logits, axis=-1, keepdims=True)) / self.T)
        p_s /= np.sum(p_s, axis=-1, keepdims=True)

        # KL Divergence: sum p_t * log(p_t / p_s)
        kl_div = np.sum(p_t * np.log(np.maximum(p_t / np.maximum(p_s, 1e-12), 1e-12)), axis=-1)
        soft_loss = float(np.mean(kl_div)) * (self.T ** 2)

        # 2. Hard Cross-Entropy Loss with true ground truth
        p_s_hard = np.exp(student_logits - np.max(student_logits, axis=-1, keepdims=True))
        p_s_hard /= np.sum(p_s_hard, axis=-1, keepdims=True)
        n = len(ground_truth)
        hard_loss = - float(np.mean(np.log(np.maximum(p_s_hard[np.arange(n), ground_truth], 1e-12))))

        total_loss = self.alpha * soft_loss + (1.0 - self.alpha) * hard_loss
        return total_loss
