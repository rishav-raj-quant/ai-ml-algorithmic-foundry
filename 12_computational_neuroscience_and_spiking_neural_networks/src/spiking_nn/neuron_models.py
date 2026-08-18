r"""
Biophysical & Phenomenological Neuron Models: Hodgkin-Huxley, Izhikevich & Leaky Integrate-and-Fire.

Formulations:
- Hodgkin-Huxley Membrane Current:
    C_m \frac{dV}{dt} = I_{\text{inj}} - \bar{g}_{\text{Na}} m^3 h (V - E_{\text{Na}}) - \bar{g}_{\text{K}} n^4 (V - E_{\text{K}}) - g_L (V - E_L)
    \frac{dx}{dt} = \alpha_x(V)(1 - x) - \beta_x(V)x, \quad x \in \{m, n, h\}
- Izhikevich 2D Model:
    \frac{dv}{dt} = 0.04 v^2 + 5 v + 140 - u + I
    \frac{du}{dt} = a (b v - u)
    \text{if } v \ge 30 \text{ mV: } v \leftarrow c, \quad u \leftarrow u + d
"""

from typing import Tuple
import numpy as np


class HodgkinHuxleyNeuron:
    """4D Biophysical Hodgkin-Huxley Squid Giant Axon Conductance Model."""

    def __init__(self, C_m: float = 1.0, g_Na: float = 120.0, g_K: float = 36.0, g_L: float = 0.3, E_Na: float = 115.0, E_K: float = -12.0, E_L: float = 10.6) -> None:
        self.C_m = float(C_m)
        self.g_Na = float(g_Na)
        self.g_K = float(g_K)
        self.g_L = float(g_L)
        self.E_Na = float(E_Na)
        self.E_K = float(E_K)
        self.E_L = float(E_L)

        # Initial resting state
        self.V = 0.0
        self.m = 0.05
        self.h = 0.60
        self.n = 0.32

    @staticmethod
    def _alpha_m(V: float) -> float:
        return 0.1 * (25.0 - V) / (np.exp((25.0 - V) / 10.0) - 1.0) if V != 25.0 else 1.0

    @staticmethod
    def _beta_m(V: float) -> float:
        return 4.0 * np.exp(- V / 18.0)

    @staticmethod
    def _alpha_h(V: float) -> float:
        return 0.07 * np.exp(- V / 20.0)

    @staticmethod
    def _beta_h(V: float) -> float:
        return 1.0 / (np.exp((30.0 - V) / 10.0) + 1.0)

    @staticmethod
    def _alpha_n(V: float) -> float:
        return 0.01 * (10.0 - V) / (np.exp((10.0 - V) / 10.0) - 1.0) if V != 10.0 else 0.1

    @staticmethod
    def _beta_n(V: float) -> float:
        return 0.125 * np.exp(- V / 80.0)

    def step(self, I_inj: float, dt: float = 0.01) -> Tuple[float, float, float, float]:
        """Numerical integration step via 1st order Euler."""
        V, m, h, n = self.V, self.m, self.h, self.n

        # Ionic currents
        I_Na = self.g_Na * (m ** 3) * h * (V - self.E_Na)
        I_K = self.g_K * (n ** 4) * (V - self.E_K)
        I_L = self.g_L * (V - self.E_L)

        # Derivatives
        dV = (I_inj - I_Na - I_K - I_L) / self.C_m
        dm = self._alpha_m(V) * (1.0 - m) - self._beta_m(V) * m
        dh = self._alpha_h(V) * (1.0 - h) - self._beta_h(V) * h
        dn = self._alpha_n(V) * (1.0 - n) - self._beta_n(V) * n

        self.V += dt * dV
        self.m += dt * dm
        self.h += dt * dh
        self.n += dt * dn

        return self.V, self.m, self.h, self.n


class IzhikevichNeuron:
    """2D Quadratic Bifurcation Model (Izhikevich, 2003)."""

    def __init__(self, a: float = 0.02, b: float = 0.2, c: float = -65.0, d: float = 8.0) -> None:
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.d = float(d)

        self.v = -65.0
        self.u = self.b * self.v

    def step(self, I: float, dt: float = 0.5) -> Tuple[float, bool]:
        """
        Executes single integration step. Returns (membrane_potential, did_spike).
        """
        v, u = self.v, self.u
        # dv/dt = 0.04 v^2 + 5 v + 140 - u + I
        dv = 0.04 * (v ** 2) + 5.0 * v + 140.0 - u + I
        du = self.a * (self.b * v - u)

        v_next = v + dt * dv
        u_next = u + dt * du

        did_spike = False
        if v_next >= 30.0:
            did_spike = True
            v_next = self.c
            u_next = u_next + self.d

        self.v = v_next
        self.u = u_next
        return self.v, did_spike


class LeakyIntegrateAndFire:
    """Standard Leaky Integrate-and-Fire (LIF) Neuron."""

    def __init__(self, tau_m: float = 10.0, v_rest: float = -70.0, v_thresh: float = -50.0, v_reset: float = -75.0, R: float = 1.0) -> None:
        self.tau_m = float(tau_m)
        self.v_rest = float(v_rest)
        self.v_thresh = float(v_thresh)
        self.v_reset = float(v_reset)
        self.R = float(R)
        self.v = float(v_rest)

    def step(self, I_inj: float, dt: float = 1.0) -> Tuple[float, bool]:
        dv = ((self.v_rest - self.v) + self.R * I_inj) / self.tau_m
        self.v += dt * dv

        did_spike = False
        if self.v >= self.v_thresh:
            did_spike = True
            self.v = self.v_reset

        return self.v, did_spike
