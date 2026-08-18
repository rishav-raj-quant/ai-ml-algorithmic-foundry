# Causal Inference & Discovery: Structural Equations, do-Calculus & Identifiability

This module provides first-principles implementations and formal derivations for causal identification, graphical d-separation, constraint-based DAG recovery, and semi-parametric treatment effect estimation.

---

## 1. Pearl's do-Calculus & Backdoor Criterion

Given a causal Directed Acyclic Graph (DAG) $\mathcal{G}$, a set of variables $Z$ satisfies the **Backdoor Criterion** relative to an ordered pair $(X, Y)$ if:
1. No node in $Z$ is a descendant of $X$.
2. $Z$ blocks every path between $X$ and $Y$ that contains an arrow into $X$ (backdoor paths).

When the backdoor criterion holds, the causal effect of $X$ on $Y$ is non-parametrically identifiable via the **Adjustment Formula**:
$$P(Y | \text{do}(X=x)) = \sum_z P(Y | X=x, Z=z) P(Z=z)$$

---

## 2. The PC Algorithm for Constraint-Based Discovery

The Peter-Clark (PC) algorithm learns the Markov Equivalence Class (represented as a Completed Partially Directed Acyclic Graph, CPDAG) under the Causal Sufficiency, Markov, and Faithfulness assumptions:
1. **Skeleton Phase**: Starts from a complete undirected graph. Iteratively tests conditional independence $X \perp\!\!\!\perp Y \mid S$ with growing subset sizes $|S| = 0, 1, 2, \dots$ using Fisher's Z-transformation:
   $$Z(\hat{\rho}_{XY \cdot S}) = \frac{1}{2} \ln \left( \frac{1 + \hat{\rho}_{XY \cdot S}}{1 - \hat{\rho}_{XY \cdot S}} \right) \sim \mathcal{N}\left( 0, \frac{1}{N - |S| - 3} \right)$$
2. **V-Structure Identification**: For unshielded triples $X - Z - Y$ with no edge $X - Y$, orients $X \to Z \leftarrow Y$ if and only if $Z \notin \text{SepSet}(X, Y)$.
3. **Meek Orientation Rules**: Propagates orientations to avoid creating new unshielded colliders or directed cycles.

---

## 3. Doubly Robust Treatment Effect Estimation

Combines an outcome regression model $\mu(x, t) = \mathbb{E}[Y | X=x, T=t]$ with a propensity score model $e(x) = P(T=1 | X=x)$:
$$\hat{\tau}_{\text{DR}} = \frac{1}{n}\sum_{i=1}^n \left[ \left( \mu_1(X_i) + \frac{T_i (Y_i - \mu_1(X_i))}{e(X_i)} \right) - \left( \mu_0(X_i) + \frac{(1 - T_i)(Y_i - \mu_0(X_i))}{1 - e(X_i)} \right) \right]$$
The estimator is **Neyman-Orthogonal** and exhibits double robustness: it remains asymptotically unbiased and $\sqrt{n}$-consistent if either $\mu$ OR $e$ is correctly specified.
