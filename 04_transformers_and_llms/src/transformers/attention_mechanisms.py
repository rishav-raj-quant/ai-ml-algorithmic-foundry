r"""
Modern Attention Mechanisms: Scaled Dot-Product, Multi-Head Attention, RoPE & KV-Caching.

Formulations:
- Attention(Q, K, V) = \text{softmax}\left( \frac{Q K^T}{\sqrt{d_k}} + M \right) V
- RoPE: R_{\Theta, m}^d x_m rotates consecutive 2D pairs by angle m \theta_i
"""

from typing import Optional, Tuple
import numpy as np


class ScaledDotProductAttention:
    """Scaled Dot-Product Attention with optional causal masking."""

    @staticmethod
    def forward(
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Q: (batch, n_heads, seq_len_q, d_k)
        K: (batch, n_heads, seq_len_k, d_k)
        V: (batch, n_heads, seq_len_k, d_v)
        """
        d_k = Q.shape[-1]
        scores = (Q @ K.swapaxes(-1, -2)) / np.sqrt(d_k)

        if mask is not None:
            # Mask is 0 where valid, -inf where masked out
            scores = np.where(mask == 0, -1e9, scores)

        # Numerically stable softmax
        max_scores = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - max_scores)
        attention_weights = exp_scores / (np.sum(exp_scores, axis=-1, keepdims=True) + 1e-12)

        output = attention_weights @ V
        return output, attention_weights


class RotaryPositionEmbedding:
    """Rotary Position Embedding (RoPE - Su et al., 2021)."""

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0) -> None:
        self.dim = dim
        self.max_seq_len = max_seq_len
        
        # Frequencies: theta_i = base^{- 2(i-1)/dim}
        half_dim = dim // 2
        inv_freq = 1.0 / (base ** (np.arange(0, half_dim, 1, dtype=np.float64) * 2.0 / dim))
        t = np.arange(max_seq_len, dtype=np.float64)
        freqs = np.outer(t, inv_freq) # (max_seq_len, half_dim)

        self.cos_cached = np.cos(freqs) # (max_seq_len, half_dim)
        self.sin_cached = np.sin(freqs) # (max_seq_len, half_dim)

    def apply_rope(self, x: np.ndarray, seq_offset: int = 0) -> np.ndarray:
        """
        x: (batch, n_heads, seq_len, dim)
        """
        seq_len = x.shape[2]
        cos = self.cos_cached[seq_offset:seq_offset + seq_len][None, None, :, :]
        sin = self.sin_cached[seq_offset:seq_offset + seq_len][None, None, :, :]

        # Split x into pairs: (x1, x2)
        half = self.dim // 2
        x1 = x[..., :half]
        x2 = x[..., half:]

        # Rotate: x_rot = [x1 * cos - x2 * sin, x1 * sin + x2 * cos]
        x_rot1 = x1 * cos - x2 * sin
        x_rot2 = x1 * sin + x2 * cos
        return np.concatenate([x_rot1, x_rot2], axis=-1)


class KVCache:
    """Autoregressive Key-Value Cache buffer for efficient O(1) per-token decoding."""

    def __init__(self, batch_size: int, n_heads: int, max_seq_len: int, d_k: int) -> None:
        self.k_cache = np.zeros((batch_size, n_heads, max_seq_len, d_k), dtype=np.float64)
        self.v_cache = np.zeros((batch_size, n_heads, max_seq_len, d_k), dtype=np.float64)
        self.current_seq_len = 0

    def update(self, k_new: np.ndarray, v_new: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        k_new, v_new: (batch, n_heads, new_tokens, d_k)
        """
        new_tokens = k_new.shape[2]
        start = self.current_seq_len
        end = start + new_tokens

        self.k_cache[:, :, start:end, :] = k_new
        self.v_cache[:, :, start:end, :] = v_new
        self.current_seq_len = end

        return self.k_cache[:, :, :end, :], self.v_cache[:, :, :end, :]


class MultiHeadAttention:
    """Multi-Head Scaled Dot-Product Attention with optional RoPE and KV-Cache."""

    def __init__(self, d_model: int, n_heads: int, use_rope: bool = True, seed: int = 42) -> None:
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.use_rope = use_rope

        rng = np.random.RandomState(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.W_q = rng.normal(0, scale, size=(d_model, d_model))
        self.W_k = rng.normal(0, scale, size=(d_model, d_model))
        self.W_v = rng.normal(0, scale, size=(d_model, d_model))
        self.W_o = rng.normal(0, scale, size=(d_model, d_model))

        self.rope = RotaryPositionEmbedding(dim=self.d_k) if use_rope else None

    def forward(
        self,
        x: np.ndarray,
        causal_mask: bool = False,
        kv_cache: Optional[KVCache] = None,
    ) -> np.ndarray:
        """
        x: (batch, seq_len, d_model)
        """
        B, T, D = x.shape
        Q = (x @ self.W_q).reshape(B, T, self.n_heads, self.d_k).swapaxes(1, 2)
        K = (x @ self.W_k).reshape(B, T, self.n_heads, self.d_k).swapaxes(1, 2)
        V = (x @ self.W_v).reshape(B, T, self.n_heads, self.d_k).swapaxes(1, 2)

        offset = kv_cache.current_seq_len if kv_cache is not None else 0
        if self.use_rope and self.rope is not None:
            Q = self.rope.apply_rope(Q, seq_offset=offset)
            K = self.rope.apply_rope(K, seq_offset=offset)

        if kv_cache is not None:
            K, V = kv_cache.update(K, V)

        T_k = K.shape[2]
        mask = None
        if causal_mask:
            # Lower triangular causal attention mask
            mask = np.tril(np.ones((T, T_k)))

        attn_out, _ = ScaledDotProductAttention.forward(Q, K, V, mask=mask)
        # Reshape back to (B, T, D)
        attn_out = attn_out.swapaxes(1, 2).reshape(B, T, D)
        return attn_out @ self.W_o
