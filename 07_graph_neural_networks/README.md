# Graph Neural Networks: Spectral Graph Theory & Message Passing

This module details the formal mathematical mechanisms of spatial and spectral Message Passing Neural Networks (MPNNs).

---

## 1. Spectral Graph Convolution (GCN)

First-order localized Chebyshev approximation of spectral graph convolutions:
$$H^{(l+1)} = \sigma\left( \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)} \right)$$
where $\tilde{A} = A + I_N$ introduces self-loops to preserve central node feature identities, and $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$ scales propagation to prevent numerical explosion.

---

## 2. Graph Attention Networks (GAT)

GAT computes parametric directional attention coefficients across graph neighborhoods:
$$\alpha_{ij} = \frac{\exp\left( \operatorname{LeakyReLU}\left( \mathbf{a}^T [\mathbf{W} h_i \,\|\, \mathbf{W} h_j] \right) \right)}{\sum_{k \in \mathcal{N}_i} \exp\left( \operatorname{LeakyReLU}\left( \mathbf{a}^T [\mathbf{W} h_i \,\|\, \mathbf{W} h_k] \right) \right)}$$
allowing non-uniform, data-dependent message weightings.
