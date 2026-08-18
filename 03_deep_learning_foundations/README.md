# Deep Learning Foundations: Computational Graphs, Backpropagation & Tensor Architectures

This module covers the core theoretical and implementation mechanisms underlying modern deep learning architectures.

---

## 1. Reverse-Mode Automatic Differentiation

For a scalar objective $\mathcal{L} = f(z_1, z_2, \dots, z_m)$, intermediate nodes in the dynamic DAG accumulate adjoint sensitivities:
$$\bar{z}_i = \frac{\partial \mathcal{L}}{\partial z_i} = \sum_{j \in \text{Children}(i)} \bar{z}_j \frac{\partial z_j}{\partial z_i}$$
Topological sorting ensures every child node evaluates its local Jacobi-vector products prior to parent backpropagation.

---

## 2. Vectorized 2D Convolution (`im2col`)

To achieve maximum computational throughput without nested loops, spatial convolution:
$$Y[n, c_{\text{out}}, h, w] = \sum_{c_{\text{in}}} \sum_{i} \sum_{j} X[n, c_{\text{in}}, h+i, w+j] W[c_{\text{out}}, c_{\text{in}}, i, j]$$
is lowered into a single dense General Matrix Multiply (GEMM):
$$Y_{\text{matrix}} = W_{\text{row}} \cdot X_{\text{col}}$$
where $X_{\text{col}} \in \mathbb{R}^{(C_{\text{in}} K_h K_w) \times (N H_{\text{out}} W_{\text{out}})}$ and $W_{\text{row}} \in \mathbb{R}^{C_{\text{out}} \times (C_{\text{in}} K_h K_w)}$.

---

## 3. Decoupled Weight Decay (AdamW)

Standard $\ell_2$ regularization couples learning rates $\eta$ with moving variance scale $\sqrt{v_t}$. AdamW decouples weight decay:
$$\theta_t = \theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \eta_t \lambda \theta_{t-1}$$
preventing excessive shrinkage on rarely updated gradient coordinates.
