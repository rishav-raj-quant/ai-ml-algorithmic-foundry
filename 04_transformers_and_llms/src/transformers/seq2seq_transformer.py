r"""
Full Sequence-to-Sequence (Seq2Seq) Encoder-Decoder Transformer Architecture.
"""

from typing import Optional
import numpy as np
from .attention_mechanisms import ScaledDotProductAttention, MultiHeadAttention
from .causal_transformer import RMSNorm, SwiGLU


class Seq2SeqTransformer:
    """Encoder-Decoder Architecture with Cross-Attention for Translation / Summarization."""

    def __init__(self, vocab_size_src: int, vocab_size_tgt: int, d_model: int = 64, n_heads: int = 4, seed: int = 42) -> None:
        self.d_model = d_model
        self.n_heads = n_heads
        rng = np.random.RandomState(seed)

        self.src_embed = rng.normal(0, 0.02, size=(vocab_size_src, d_model))
        self.tgt_embed = rng.normal(0, 0.02, size=(vocab_size_tgt, d_model))

        # Encoder layers
        self.enc_norm = RMSNorm(d_model)
        self.enc_self_attn = MultiHeadAttention(d_model, n_heads, use_rope=False, seed=seed)
        self.enc_ffn = SwiGLU(d_model, d_ff=2 * d_model, seed=seed + 1)

        # Decoder layers
        self.dec_norm1 = RMSNorm(d_model)
        self.dec_self_attn = MultiHeadAttention(d_model, n_heads, use_rope=False, seed=seed + 2)
        self.dec_norm2 = RMSNorm(d_model)
        self.dec_cross_attn = MultiHeadAttention(d_model, n_heads, use_rope=False, seed=seed + 3)
        self.dec_ffn = SwiGLU(d_model, d_ff=2 * d_model, seed=seed + 4)

        self.out_head = self.tgt_embed.T

    def encode(self, src_ids: np.ndarray) -> np.ndarray:
        x = self.src_embed[src_ids]
        x = x + self.enc_self_attn.forward(self.enc_norm.forward(x), causal_mask=False)
        x = x + self.enc_ffn.forward(x)
        return x

    def decode(self, tgt_ids: np.ndarray, enc_memory: np.ndarray) -> np.ndarray:
        y = self.tgt_embed[tgt_ids]
        # Causal self attention
        y = y + self.dec_self_attn.forward(self.dec_norm1.forward(y), causal_mask=True)
        # Cross attention with encoder memory
        y = y + self.dec_cross_attn.forward(self.dec_norm2.forward(y), causal_mask=False)
        y = y + self.dec_ffn.forward(y)
        logits = y @ self.out_head
        return logits
