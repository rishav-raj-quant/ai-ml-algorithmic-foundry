r"""
Unit Tests for 08_optimization_and_search suite.
"""

import numpy as np
import pytest

from optimization.unconstrained_convex import ConjugateGradientSolver, LBFGSOptimizer, NelderMeadSimplex
from optimization.evolutionary_algorithms import GeneticAlgorithm, ParticleSwarmOptimizer
from optimization.tree_search import MonteCarloTreeSearch


def test_quadratic_minimization_cg_and_lbfgs():
    # Sphere function f(x) = 0.5 * x^T A x - b^T x
    A = np.array([[3.0, 1.0], [1.0, 2.0]])
    b = np.array([1.0, 2.0])
    x_exact = np.linalg.solve(A, b)

    f = lambda x: 0.5 * float(x @ A @ x) - float(np.dot(b, x))
    grad = lambda x: A @ x - b
    x0 = np.array([10.0, -5.0])

    # Conjugate Gradient
    cg = ConjugateGradientSolver()
    x_cg, f_cg = cg.minimize(f, grad, x0)
    assert np.allclose(x_cg, x_exact, atol=1e-3)

    # L-BFGS
    lbfgs = LBFGSOptimizer()
    x_lbfgs, f_lbfgs = lbfgs.minimize(f, grad, x0)
    assert np.allclose(x_lbfgs, x_exact, atol=1e-3)


def test_nelder_mead_simplex():
    # Rosenbrock 2D function: f(x, y) = (1 - x)^2 + 100(y - x^2)^2, global min at (1, 1)
    rosen = lambda x: (1.0 - x[0])**2 + 100.0 * (x[1] - x[0]**2)**2
    nm = NelderMeadSimplex(max_iter=300)
    x_opt, f_opt = nm.minimize(rosen, x0=np.array([0.0, 0.0]))
    assert np.allclose(x_opt, np.array([1.0, 1.0]), atol=0.05)


def test_genetic_algorithm_and_pso():
    # Sphere objective f(x) = sum(x^2), min at 0
    sphere = lambda x: float(np.sum(x ** 2))
    bounds = (np.array([-5.0, -5.0]), np.array([5.0, 5.0]))

    ga = GeneticAlgorithm(pop_size=30, n_generations=50)
    x_ga, f_ga = ga.minimize(sphere, bounds)
    assert f_ga < 0.1

    pso = ParticleSwarmOptimizer(n_particles=20, max_iter=40)
    x_pso, f_pso = pso.minimize(sphere, bounds)
    assert f_pso < 0.05


def test_monte_carlo_tree_search():
    # Simple counting environment: target is reaching 5 in minimum steps
    def get_actions(s):
        return [0, 1] if s < 5 else []

    def step(s, a):
        s_next = s + (1 if a == 1 else -1)
        r = 10.0 if s_next == 5 else -1.0
        done = (s_next >= 5 or s_next <= 0)
        return s_next, r, done

    mcts = MonteCarloTreeSearch(n_simulations=50, seed=42)
    best_action = mcts.search(root_state=4, get_legal_actions_fn=get_actions, step_fn=step)
    assert best_action == 1
