r"""
Unit Tests for 04_transformers_and_llms suite.
"""

import numpy as np
import pytest

from transformers.attention_mechanisms import ScaledDotProductAttention, MultiHeadAttention, RotaryPositionEmbedding, KVCache
from transformers.causal_transformer import CausalGPTTransformer, RMSNorm, SwiGLU
from transformers.seq2seq_transformer import Seq2SeqTransformer


def test_scaled_dot_product_and_rope():
    B, H, T, D = 2, 4, 8, 16
    Q = np.random.normal(0, 1, size=(B, H, T, D))
    K = np.random.normal(0, 1, size=(B, H, T, D))
    V = np.random.normal(0, 1, size=(B, H, T, D))

    rope = RotaryPositionEmbedding(dim=D)
    Q_rot = rope.apply_rope(Q)
    K_rot = rope.apply_rope(K)
    assert Q_rot.shape == (B, H, T, D)

    # Attention with causal mask
    mask = np.tril(np.ones((T, T)))
    out, weights = ScaledDotProductAttention.forward(Q_rot, K_rot, V, mask=mask)
    assert out.shape == (B, H, T, D)
    # Upper triangular attention weights should be exactly 0
    assert np.allclose(weights[:, :, 0, 1:], 0.0)


def test_kv_cache_buffer():
    cache = KVCache(batch_size=2, n_heads=4, max_seq_len=32, d_k=16)
    k1 = np.random.normal(0, 1, size=(2, 4, 5, 16))
    v1 = np.random.normal(0, 1, size=(2, 4, 5, 16))
    k_cached, v_cached = cache.update(k1, v1)
    assert k_cached.shape == (2, 4, 5, 16)
    assert cache.current_seq_len == 5

    # Incremental token append
    k2 = np.random.normal(0, 1, size=(2, 4, 1, 16))
    v2 = np.random.normal(0, 1, size=(2, 4, 1, 16))
    k_cached2, v_cached2 = cache.update(k2, v2)
    assert k_cached2.shape == (2, 4, 6, 16)
    assert cache.current_seq_len == 6


def test_causal_gpt_generation():
    model = CausalGPTTransformer(vocab_size=50, d_model=32, n_heads=4, n_layers=2, d_ff=64)
    prompt = np.array([[1, 5, 12]])
    logits = model.forward(prompt)
    assert logits.shape == (1, 3, 50)

    generated = model.generate(prompt, max_new_tokens=5, temperature=0.7)
    assert len(generated) == 8


def test_seq2seq_transformer():
    model = Seq2SeqTransformer(vocab_size_src=40, vocab_size_tgt=40, d_model=32, n_heads=4)
    src_ids = np.array([[3, 10, 25, 4]])
    tgt_ids = np.array([[1, 8, 14]])

    enc_mem = model.encode(src_ids)
    assert enc_mem.shape == (1, 4, 32)

    logits = model.decode(tgt_ids, enc_mem)
    assert logits.shape == (1, 3, 40)
