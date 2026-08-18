# Reinforcement Learning: Bellman Operators, Policy Gradients & Deep RL

This module details the formal mathematical principles governing Markov Decision Processes (MDPs), value-based methods, and policy gradient algorithms.

---

## 1. Bellman Optimality Equations

For an MDP defined by $\langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$:
$$V^*(s) = \max_{a \in \mathcal{A}} \sum_{s' \in \mathcal{S}} \mathcal{P}(s' | s, a) \left[ \mathcal{R}(s, a, s') + \gamma V^*(s') \right]$$
The Bellman backup operator $\mathcal{T}^* V$ is a $\gamma$-contraction mapping under the infinity norm:
$$\|\mathcal{T}^* V_1 - \mathcal{T}^* V_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$$
guaranteeing unique fixed-point convergence $V_k \to V^*$ via Banach's Fixed-Point Theorem.

---

## 2. Policy Gradient Theorem & PPO

The objective $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} [R(\tau)]$ has gradient:
$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t | s_t) \hat{A}_t \right]$$

### Proximal Policy Optimization (PPO-Clip)
PPO restricts policy updates to a trusted trust-region neighborhood via clipping:
$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta)\hat{A}_t, \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right]$$
where $r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{\text{old}}}(a_t | s_t)}$ and $\hat{A}_t$ is computed via **Generalized Advantage Estimation (GAE)**:
$$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^\infty (\gamma \lambda)^l \delta_{t+l}^V, \quad \delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$$
