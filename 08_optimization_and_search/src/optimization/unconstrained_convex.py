r"""
Unconstrained Optimization: Conjugate Gradient, L-BFGS Two-Loop Recursion & Nelder-Mead Simplex.

L-BFGS Two-Loop Recursion:
    q = g_k
    \text{For } i = k-1 \dots k-m:
        \alpha_i = \rho_i s_i^T q, \quad q \leftarrow q - \alpha_i y_i
    r = \gamma_k q, \quad \gamma_k = \frac{s_{k-1}^T y_{k-1}}{y_{k-1}^T y_{k-1}}
    \text{For } i = k-m \dots k-1:
        \beta = \rho_i y_i^T r, \quad r \leftarrow r + s_i (\alpha_i - \beta)
"""

from typing import Callable, List, Optional, Tuple
import numpy as np


class ConjugateGradientSolver:
    """Non-linear Fletcher-Reeves / Polak-Ribière Conjugate Gradient."""

    def __init__(self, max_iter: int = 100, tol: float = 1e-6) -> None:
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        grad_fn: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        x = x0.copy().astype(np.float64)
        g = grad_fn(x)
        d = - g

        for _ in range(self.max_iter):
            if np.linalg.norm(g) < self.tol:
                break

            # Backtracking line search
            alpha = 1.0
            f0 = func(x)
            c1 = 1e-4
            while func(x + alpha * d) > f0 + c1 * alpha * np.dot(g, d) and alpha > 1e-8:
                alpha *= 0.5

            x_next = x + alpha * d
            g_next = grad_fn(x_next)

            # Polak-Ribière update: beta = g_{k+1}^T (g_{k+1} - g_k) / ||g_k||^2
            beta = float(np.dot(g_next, g_next - g) / (np.dot(g, g) + 1e-12))
            beta = max(0.0, beta) # Automatic reset

            d = - g_next + beta * d
            x = x_next
            g = g_next

        return x, float(func(x))


class LBFGSOptimizer:
    """Limited-Memory BFGS (L-BFGS) with Two-Loop Recursion."""

    def __init__(self, history_size: int = 10, max_iter: int = 100, tol: float = 1e-6) -> None:
        self.m = int(history_size)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        grad_fn: Callable[[np.ndarray], np.ndarray],
        x0: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        x = x0.copy().astype(np.float64)
        s_history: List[np.ndarray] = []
        y_history: List[np.ndarray] = []
        rho_history: List[float] = []

        for _ in range(self.max_iter):
            g = grad_fn(x)
            if np.linalg.norm(g) < self.tol:
                break

            # --- L-BFGS Two-Loop Recursion ---
            q = g.copy()
            alphas = []
            k = len(s_history)

            # First loop: backwards
            for i in reversed(range(k)):
                s_i = s_history[i]
                y_i = y_history[i]
                rho_i = rho_history[i]

                alpha_i = rho_i * float(np.dot(s_i, q))
                alphas.append(alpha_i)
                q -= alpha_i * y_i

            alphas.reverse()

            # Initial Hessian scale H_0 = gamma * I
            if k > 0:
                gamma = float(np.dot(s_history[-1], y_history[-1]) / (np.dot(y_history[-1], y_history[-1]) + 1e-12))
            else:
                gamma = 1.0

            r = gamma * q

            # Second loop: forwards
            for i in range(k):
                s_i = s_history[i]
                y_i = y_history[i]
                rho_i = rho_history[i]
                alpha_i = alphas[i]

                beta = rho_i * float(np.dot(y_i, r))
                r += s_i * (alpha_i - beta)

            # Search direction: d = - r
            d = - r

            # Backtracking line search
            lr = 1.0
            f0 = func(x)
            c1 = 1e-4
            while func(x + lr * d) > f0 + c1 * lr * np.dot(g, d) and lr > 1e-8:
                lr *= 0.5

            x_next = x + lr * d
            g_next = grad_fn(x_next)

            s_k = x_next - x
            y_k = g_next - g
            sy = float(np.dot(s_k, y_k))

            if sy > 1e-12:
                if len(s_history) >= self.m:
                    s_history.pop(0)
                    y_history.pop(0)
                    rho_history.pop(0)

                s_history.append(s_k)
                y_history.append(y_k)
                rho_history.append(1.0 / sy)

            x = x_next

        return x, float(func(x))


class NelderMeadSimplex:
    """Derivative-free Nelder-Mead Simplex heuristic optimizer."""

    def __init__(self, max_iter: int = 200, tol: float = 1e-5) -> None:
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def minimize(self, func: Callable[[np.ndarray], float], x0: np.ndarray) -> Tuple[np.ndarray, float]:
        n = len(x0)
        # Create initial simplex: n + 1 vertices
        simplex = [x0.copy()]
        for i in range(n):
            v = x0.copy()
            v[i] += 0.05 if v[i] == 0 else 0.05 * v[i]
            simplex.append(v)

        alpha, gamma, rho, sigma = 1.0, 2.0, 0.5, 0.5

        for _ in range(self.max_iter):
            simplex.sort(key=func)
            f_vals = [func(x) for x in simplex]

            if np.std(f_vals) < self.tol:
                break

            # Centroid of all points except worst
            centroid = np.mean(simplex[:-1], axis=0)

            # Reflection
            x_r = centroid + alpha * (centroid - simplex[-1])
            f_r = func(x_r)

            if f_vals[0] <= f_r < f_vals[-2]:
                simplex[-1] = x_r
            elif f_r < f_vals[0]:
                # Expansion
                x_e = centroid + gamma * (x_r - centroid)
                simplex[-1] = x_e if func(x_e) < f_r else x_r
            else:
                # Contraction
                x_c = centroid + rho * (simplex[-1] - centroid)
                if func(x_c) < f_vals[-1]:
                    simplex[-1] = x_c
                else:
                    # Shrink
                    for i in range(1, n + 1):
                        simplex[i] = simplex[0] + sigma * (simplex[i] - simplex[0])

        return simplex[0], float(func(simplex[0]))
