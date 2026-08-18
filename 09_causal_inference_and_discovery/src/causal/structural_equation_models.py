r"""
Structural Equation Models (SEMs) & Exact Causal Identifiability Adjustments.

Formulations:
- Backdoor Adjustment Formula:
    P(Y | \text{do}(X=x)) = \sum_z P(Y | X=x, Z=z) P(Z=z)
- Frontdoor Adjustment Formula:
    P(Y | \text{do}(X=x)) = \sum_m P(M=m | X=x) \sum_{x'} P(Y | X=x', M=m) P(X=x')
"""

from typing import Callable, Dict, List, Optional, Tuple
import numpy as np


class StructuralEquationModel:
    r"""
    Non-Linear Structural Equation Model (SEM) with additive noise:
        X_i = f_i(\text{PA}_i) + \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, \sigma_i^2)
    """

    def __init__(self, topological_order: List[str]) -> None:
        self.order = topological_order
        self.equations: Dict[str, Tuple[List[str], Callable[[np.ndarray, np.ndarray], np.ndarray]]] = {}
        self.noise_stds: Dict[str, float] = {}

    def add_variable(
        self,
        name: str,
        parents: List[str],
        func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        noise_std: float = 1.0,
    ) -> None:
        self.equations[name] = (parents, func)
        self.noise_stds[name] = float(noise_std)

    def sample(
        self,
        n_samples: int = 1000,
        interventions: Optional[Dict[str, float]] = None,
        seed: int = 42,
    ) -> Dict[str, np.ndarray]:
        r"""
        Samples observational or interventional distributions under Pearl's \text{do}(X=x) operator.
        """
        rng = np.random.RandomState(seed)
        data: Dict[str, np.ndarray] = {}
        interventions = interventions or {}

        for var in self.order:
            if var in interventions:
                # Pearl's do-intervention: fix variable to constant value, severing parent edges
                data[var] = np.full(n_samples, interventions[var], dtype=np.float64)
            else:
                parents, func = self.equations[var]
                noise = rng.normal(0, self.noise_stds[var], size=n_samples)
                if not parents:
                    parent_vals = np.zeros((n_samples, 0))
                else:
                    parent_vals = np.column_stack([data[p] for p in parents])
                data[var] = func(parent_vals, noise)

        return data


class BackdoorAdjustment:
    r"""
    Computes Average Treatment Effect (ATE) under the Backdoor Criterion:
        \mathbb{E}[Y | \text{do}(T=1)] - \mathbb{E}[Y | \text{do}(T=0)]
        = \int \left( \mathbb{E}[Y | T=1, Z=z] - \mathbb{E}[Y | T=0, Z=z] \right) dP(Z)
    """

    @staticmethod
    def estimate_ate(T: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> float:
        r"""
        Parametric regression-based backdoor adjustment estimator.
        T: binary treatment (N,)
        Y: outcome (N,)
        Z: confounder matrix (N, d)
        """
        N = len(T)
        Z_mat = np.column_stack([np.ones(N), Z])

        # Separate regression surfaces for treated and control
        mask_t1 = (T == 1)
        mask_t0 = (T == 0)

        # Regress Y on Z for T=1
        beta_1 = np.linalg.lstsq(Z_mat[mask_t1], Y[mask_t1], rcond=None)[0]
        # Regress Y on Z for T=0
        beta_0 = np.linalg.lstsq(Z_mat[mask_t0], Y[mask_t0], rcond=None)[0]

        # Potential outcome predictions across entire empirical population distribution P(Z)
        y1_pred = Z_mat @ beta_1
        y0_pred = Z_mat @ beta_0

        ate = float(np.mean(y1_pred - y0_pred))
        return ate


class FrontdoorAdjustment:
    r"""
    Computes Causal Effect using intermediate mediator M satisfying the Frontdoor Criterion:
        P(Y | \text{do}(T=t)) = \sum_m P(M=m | T=t) \sum_{t'} P(Y | T=t', M=m) P(T=t')
    """

    @staticmethod
    def estimate_causal_effect(T: np.ndarray, M: np.ndarray, Y: np.ndarray) -> float:
        N = len(T)
        # Step 1: Linear effect of T on mediator M: M = gamma_0 + gamma_1 * T
        gamma = np.linalg.lstsq(np.column_stack([np.ones(N), T]), M, rcond=None)[0]
        gamma_1 = gamma[1]

        # Step 2: Linear effect of M on Y controlling for T: Y = alpha + beta * M + theta * T
        design = np.column_stack([np.ones(N), M, T])
        reg_y = np.linalg.lstsq(design, Y, rcond=None)[0]
        beta = reg_y[1]

        # Total Frontdoor causal effect = gamma_1 * beta
        total_effect = float(gamma_1 * beta)
        return total_effect
