r"""
Causal Generative Transformer Architecture (GPT-style Decoder-Only).

Features:
- RMSNorm pre-normalization
- SwiGLU (Swish Gated Linear Unit) Feed-Forward Network
- Causal Masked Multi-Head Attention with RoPE
- Autoregressive Generation with Top-k & Temperature sampling
"""

from typing import List, Optional, Tuple
import numpy as np
from .attention_mechanisms import MultiHeadAttention, KVCache


class RMSNorm:
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        self.eps = eps
        self.weight = np.ones(dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + self.eps)
        return (x / rms) * self.weight


class SwiGLU:
    r"""
    Swish Gated Linear Unit (Shazeer, 2020):
        \text{SwiGLU}(x) = (x W_g \odot \sigma(x W_g)) \cdot (x W_1) \cdot W_2
    """

    def __init__(self, d_model: int, d_ff: int, seed: int = 42) -> None:
        rng = np.random.RandomState(seed)
        scale = 1.0 / np.sqrt(d_model)
        self.W_gate = rng.normal(0, scale, size=(d_model, d_ff))
        self.W_up = rng.normal(0, scale, size=(d_model, d_ff))
        self.W_down = rng.normal(0, 1.0 / np.sqrt(d_ff), size=(d_ff, d_model))

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(- np.clip(x, -20.0, 20.0)))

    def forward(self, x: np.ndarray) -> np.ndarray:
        gate = self._silu(x @ self.W_gate)
        up = x @ self.W_up
        return (gate * up) @ self.W_down


class TransformerBlock:
    """Pre-LayerNorm Decoder Transformer Block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, seed: int = 42) -> None:
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, use_rope=True, seed=seed)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, seed=seed + 1)

    def forward(
        self,
        x: np.ndarray,
        causal_mask: bool = True,
        kv_cache: Optional[KVCache] = None,
    ) -> np.ndarray:
        # Residual connection 1: Attention
        x_norm = self.norm1.forward(x)
        attn_out = self.attn.forward(x_norm, causal_mask=causal_mask, kv_cache=kv_cache)
        x = x + attn_out

        # Residual connection 2: Feed-Forward
        ffn_out = self.ffn.forward(self.norm2.forward(x))
        x = x + ffn_out
        return x


class CausalGPTTransformer:
    """
    Complete Causal Autoregressive Language Model Architecture.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        max_seq_len: int = 256,
        seed: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.n_layers = n_layers

        rng = np.random.RandomState(seed)
        self.token_embeddings = rng.normal(0, 0.02, size=(vocab_size, d_model))
        self.blocks = [
            TransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, seed=seed + i)
            for i in range(n_layers)
        ]
        self.norm_f = RMSNorm(d_model)
        # Tied lm_head projection
        self.lm_head = self.token_embeddings.T

    def forward(self, input_ids: np.ndarray, kv_caches: Optional[List[KVCache]] = None) -> np.ndarray:
        """
        input_ids: (batch, seq_len)
        Returns logits: (batch, seq_len, vocab_size)
        """
        x = self.token_embeddings[input_ids] # (B, T, d_model)

        for i, block in enumerate(self.blocks):
            cache_i = kv_caches[i] if kv_caches is not None else None
            x = block.forward(x, causal_mask=True, kv_cache=cache_i)

        x = self.norm_f.forward(x)
        logits = x @ self.lm_head
        return logits

    def generate(
        self,
        prompt_ids: np.ndarray,
        max_new_tokens: int = 20,
        temperature: float = 0.8,
        top_k: int = 5,
        seed: int = 42,
    ) -> np.ndarray:
        """
        Autoregressive text generation with temperature and top-k filtering.
        """
        rng = np.random.RandomState(seed)
        curr_ids = list(prompt_ids.ravel())

        for _ in range(max_new_tokens):
            input_tensor = np.array([curr_ids[-self.max_seq_len:]])
            logits = self.forward(input_tensor)
            next_token_logits = logits[0, -1, :] / max(temperature, 1e-4)

            # Top-k filtering
            top_indices = np.argsort(next_token_logits)[-top_k:]
            filtered_logits = np.full_like(next_token_logits, -1e9)
            filtered_logits[top_indices] = next_token_logits[top_indices]

            # Softmax
            exp_l = np.exp(filtered_logits - np.max(filtered_logits))
            probs = exp_l / np.sum(exp_l)

            next_token = int(rng.choice(len(probs), p=probs))
            curr_ids.append(next_token)

        return np.array(curr_ids)
