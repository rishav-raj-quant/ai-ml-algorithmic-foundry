# Optimization & Search: Quasi-Newton Duality, Swarm Intelligence & MCTS

This module details continuous unconstrained convex optimization, population-based metaheuristics, and heuristic tree search algorithms.

---

## 1. Limited-Memory BFGS (L-BFGS Two-Loop Recursion)

L-BFGS approximates the inverse Hessian $H_k \approx (\nabla^2 f(x_k))^{-1}$ implicitly using the last $m$ displacement vectors $s_k = x_{k+1} - x_k$ and gradient differences $y_k = g_{k+1} - g_k$ via the **Two-Loop Recursion Algorithm**:
1. Backward loop computes projection coefficients $\alpha_i = \rho_i s_i^T q$.
2. Forward loop reconstructs search direction $r = H_k g_k$ using scaling $\gamma_k = \frac{s_{k-1}^T y_{k-1}}{y_{k-1}^T y_{k-1}}$.
Memory complexity drops from $O(d^2)$ to $O(m \cdot d)$.

---

## 2. Monte Carlo Tree Search (MCTS & UCT)

Balances exploration of unvisited game tree states against exploitation of high-value paths via the **Upper Confidence Bound for Trees (UCT)**:
$$\operatorname{UCT}(s, a) = Q(s, a) + 2 C_p \sqrt{\frac{2 \ln N(s)}{N(s, a)}}$$
Four asynchronous phases execute iteratively:
1. **Selection**: Descend via UCT tree policy.
2. **Expansion**: Append unexplored action children.
3. **Simulation**: Execute lightweight default rollout policy to terminal state.
4. **Backpropagation**: Propagate episode value returns back to the root node.
