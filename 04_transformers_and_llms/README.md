# Transformers & Large Language Models: Attention Theory & Generative Architectures

This module provides the mathematical formulations and complete first-principles implementations of modern generative transformer architectures.

---

## 1. Scaled Dot-Product & Multi-Head Attention

For Query $Q \in \mathbb{R}^{n \times d_k}$, Key $K \in \mathbb{R}^{m \times d_k}$, and Value $V \in \mathbb{R}^{m \times d_v}$:
$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\left( \frac{Q K^T}{\sqrt{d_k}} + M \right) V$$
where $M_{ij} = -\infty$ for $j > i$ enforces strict autoregressive causality.

Multi-Head Attention projects inputs into $h$ distinct representation subspaces:
$$\operatorname{MultiHead}(Q, K, V) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h) W^O, \quad \text{head}_i = \operatorname{Attention}(Q W_i^Q, K W_i^K, V W_i^V)$$

---

## 2. Rotary Position Embeddings (RoPE)

RoPE encodes relative token distances by rotating 2D feature pairs in the complex plane:
$$R_{\Theta, m}^d = \operatorname{diag}\left( R_{\theta_1, m}, R_{\theta_2, m}, \dots, R_{\theta_{d/2}, m} \right)$$
where:
$$R_{\theta_i, m} = \begin{pmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{pmatrix}, \quad \theta_i = 10000^{-2(i-1)/d}$$
guaranteeing $\langle R_{\Theta, m} q, R_{\Theta, n} k \rangle = g(q, k, m - n)$.

---

## 3. RMSNorm & SwiGLU

### Root Mean Square Layer Normalization (RMSNorm)
$$\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$

### Swish Gated Linear Unit (SwiGLU)
$$\operatorname{SwiGLU}(x) = \left( \operatorname{SiLU}(x W_{\text{gate}}) \odot x W_{\text{up}} \right) W_{\text{down}}$$
