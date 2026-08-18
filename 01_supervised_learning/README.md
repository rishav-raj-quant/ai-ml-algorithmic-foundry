# Supervised Learning Foundations: Mathematical Theory & First-Principles Derivations

This module presents the mathematical foundations, loss surface formulations, duality theorems, and exact optimization algorithms for supervised learning.

---

## 1. Linear Regression, Ridge & Lasso Coordinate Descent

### Ordinary Least Squares (OLS)
Given dataset $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n$ with design matrix $X \in \mathbb{R}^{n \times d}$ and targets $y \in \mathbb{R}^n$, empirical risk minimization under $\ell_2$ loss:
$$\min_\beta \frac{1}{2n} \|y - X\beta\|_2^2$$
Setting $\nabla_\beta \mathcal{L}(\beta) = -\frac{1}{n} X^T (y - X\beta) = 0$ yields the **Normal Equations**:
$$\hat{\beta}_{\text{OLS}} = (X^T X)^{-1} X^T y$$

### Ridge Regression (Tikhonov Regularization)
Imposes an $\ell_2$ parameter shrinkage penalty to condition ill-posed Gram matrices:
$$\min_\beta \frac{1}{2n} \|y - X\beta\|_2^2 + \frac{\lambda}{2} \|\beta\|_2^2 \implies \hat{\beta}_{\text{Ridge}} = (X^T X + n\lambda I)^{-1} X^T y$$

### Lasso (L1 Regularization via Cyclical Coordinate Descent)
$$\min_\beta \frac{1}{2n} \|y - X\beta\|_2^2 + \lambda \|\beta\|_1$$
Because $\|\beta\|_1$ is non-differentiable at 0, subgradient calculus yields the univariate coordinate update:
$$\beta_j \leftarrow \frac{S\left(\sum_{i=1}^n x_{ij}(y_i - \sum_{k \neq j} x_{ik}\beta_k), n\lambda\right)}{\sum_{i=1}^n x_{ij}^2}$$
where $S(z, \gamma) = \operatorname{sign}(z) \max(|z| - \gamma, 0)$ is the **Soft-Thresholding Operator**.

---

## 2. Support Vector Machines & Sequential Minimal Optimization (SMO)

The primal soft-margin SVM optimization problem:
$$\min_{w, b, \xi} \frac{1}{2}\|w\|_2^2 + C \sum_{i=1}^n \xi_i \quad \text{s.t.} \quad y_i(w^T \phi(x_i) + b) \ge 1 - \xi_i, \quad \xi_i \ge 0$$
Using Lagrange multipliers $\alpha_i \ge 0, \mu_i \ge 0$, the Wolfe dual problem becomes:
$$\max_\alpha \sum_{i=1}^n \alpha_i - \frac{1}{2}\sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j K(x_i, x_j) \quad \text{s.t.} \quad 0 \le \alpha_i \le C, \quad \sum_{i=1}^n \alpha_i y_i = 0$$
Platt's SMO algorithm analytically optimizes pairs $(\alpha_1, \alpha_2)$ along the linear constraint $\alpha_1 y_1 + \alpha_2 y_2 = \zeta$.

---

## 3. Tree Ensembles & Gradient Boosted Trees

### Exact Second-Order Gradient Boosting
For an arbitrary differentiable loss function $L(y, \hat{y})$, the objective at step $m$ is approximated via Taylor expansion:
$$\tilde{\mathcal{L}}^{(m)} \approx \sum_{i=1}^n \left[ g_i f_m(x_i) + \frac{1}{2} h_i f_m(x_i)^2 \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$$
where $g_i = \partial_{\hat{y}} L(y_i, \hat{y}^{(m-1)})$ and $h_i = \partial_{\hat{y}}^2 L(y_i, \hat{y}^{(m-1)})$.
The optimal split gain evaluated for candidate partition $I_L \cup I_R = I$ is:
$$\text{Gain} = \frac{1}{2}\left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma$$
