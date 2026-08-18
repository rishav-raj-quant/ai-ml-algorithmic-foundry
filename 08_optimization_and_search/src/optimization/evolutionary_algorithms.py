r"""
Evolutionary & Swarm Intelligence Algorithms: Genetic Algorithm (GA) & Particle Swarm Optimization (PSO).
"""

from typing import Callable, List, Optional, Tuple
import numpy as np


class GeneticAlgorithm:
    """Continuous Genetic Algorithm with tournament selection, uniform crossover, and Gaussian mutation."""

    def __init__(
        self,
        pop_size: int = 50,
        n_generations: int = 100,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.8,
        seed: int = 42,
    ) -> None:
        self.pop_size = pop_size
        self.n_gen = n_generations
        self.mut_rate = float(mutation_rate)
        self.cx_rate = float(crossover_rate)
        self.rng = np.random.RandomState(seed)

    def minimize(
        self,
        fitness_fn: Callable[[np.ndarray], float],
        bounds: Tuple[np.ndarray, np.ndarray],
    ) -> Tuple[np.ndarray, float]:
        lb, ub = bounds
        d = len(lb)

        # Initialize population
        pop = self.rng.uniform(lb, ub, size=(self.pop_size, d))
        best_ind = pop[0]
        best_fit = np.inf

        for _ in range(self.n_gen):
            fitnesses = np.array([fitness_fn(ind) for ind in pop])
            min_idx = np.argmin(fitnesses)
            if fitnesses[min_idx] < best_fit:
                best_fit = float(fitnesses[min_idx])
                best_ind = pop[min_idx].copy()

            new_pop = [best_ind.copy()] # Elitism

            while len(new_pop) < self.pop_size:
                # Tournament selection
                i1, i2 = self.rng.choice(self.pop_size, size=2, replace=False)
                p1 = pop[i1] if fitnesses[i1] < fitnesses[i2] else pop[i2]
                i3, i4 = self.rng.choice(self.pop_size, size=2, replace=False)
                p2 = pop[i3] if fitnesses[i3] < fitnesses[i4] else pop[i4]

                # Crossover
                if self.rng.rand() < self.cx_rate:
                    alpha = self.rng.rand(d)
                    child = alpha * p1 + (1.0 - alpha) * p2
                else:
                    child = p1.copy()

                # Mutation
                if self.rng.rand() < self.mut_rate:
                    child += self.rng.normal(0, 0.1 * (ub - lb))
                    child = np.clip(child, lb, ub)

                new_pop.append(child)

            pop = np.array(new_pop)

        return best_ind, best_fit


class ParticleSwarmOptimizer:
    r"""
    Particle Swarm Optimization (Kennedy & Eberhart, 1995):
        v_i \leftarrow w v_i + c_1 r_1 (p_i - x_i) + c_2 r_2 (g - x_i)
        x_i \leftarrow x_i + v_i
    """

    def __init__(
        self,
        n_particles: int = 30,
        max_iter: int = 100,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        seed: int = 42,
    ) -> None:
        self.n_p = n_particles
        self.max_iter = max_iter
        self.w = float(w)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.rng = np.random.RandomState(seed)

    def minimize(
        self,
        cost_fn: Callable[[np.ndarray], float],
        bounds: Tuple[np.ndarray, np.ndarray],
    ) -> Tuple[np.ndarray, float]:
        lb, ub = bounds
        d = len(lb)

        X = self.rng.uniform(lb, ub, size=(self.n_p, d))
        V = self.rng.uniform(- np.abs(ub - lb) * 0.1, np.abs(ub - lb) * 0.1, size=(self.n_p, d))

        p_best = X.copy()
        p_best_cost = np.array([cost_fn(x) for x in X])

        g_best_idx = np.argmin(p_best_cost)
        g_best = p_best[g_best_idx].copy()
        g_best_cost = float(p_best_cost[g_best_idx])

        for _ in range(self.max_iter):
            r1 = self.rng.rand(self.n_p, d)
            r2 = self.rng.rand(self.n_p, d)

            # Velocity update
            V = self.w * V + self.c1 * r1 * (p_best - X) + self.c2 * r2 * (g_best - X)
            # Position update
            X = np.clip(X + V, lb, ub)

            costs = np.array([cost_fn(x) for x in X])
            improved = costs < p_best_cost
            p_best[improved] = X[improved]
            p_best_cost[improved] = costs[improved]

            min_idx = np.argmin(p_best_cost)
            if p_best_cost[min_idx] < g_best_cost:
                g_best_cost = float(p_best_cost[min_idx])
                g_best = p_best[min_idx].copy()

        return g_best, g_best_cost
