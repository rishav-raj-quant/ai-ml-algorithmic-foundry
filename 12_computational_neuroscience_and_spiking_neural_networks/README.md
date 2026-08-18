# Computational Neuroscience & Spiking Neural Networks: Biophysics, STDP & Surrogate Gradients

This module presents the biophysical mathematical foundations of neural dynamics, spike-based plasticities, and surrogate gradient backpropagation through time.

---

## 1. Biophysical Conductance: The Hodgkin-Huxley Model

The membrane potential $V$ follows the non-linear parallel-conductance circuit equation:
$$C_m \frac{dV}{dt} = I_{\text{inj}} - \bar{g}_{\text{Na}} m^3 h (V - E_{\text{Na}}) - \bar{g}_{\text{K}} n^4 (V - E_{\text{K}}) - g_L (V - E_L)$$
where gating variables $x \in \{m, n, h\}$ follow first-order voltage-dependent transition kinetics:
$$\frac{dx}{dt} = \alpha_x(V)(1 - x) - \beta_x(V)x$$

---

## 2. Spike-Timing-Dependent Plasticity (STDP)

Synaptic efficacy changes $\Delta W$ depend on the exact millisecond temporal difference $\Delta t = t_{\text{post}} - t_{\text{pre}}$:
$$\Delta W = \begin{cases} A_+ \exp\left(-\frac{\Delta t}{\tau_+}\right) & \text{if } \Delta t > 0 \quad \text{(Long-Term Potentiation)} \\ - A_- \exp\left(\frac{\Delta t}{\tau_-}\right) & \text{if } \Delta t < 0 \quad \text{(Long-Term Depression)} \end{cases}$$
providing a biologically plausible unsupervised timing rule for spike-coincidence detection.

---

## 3. Surrogate Gradient Backpropagation (SNN-BPTT)

The non-differentiable Dirac delta / Heaviside threshold function $S(t) = \Theta(U(t) - V_{\text{th}})$ prohibits standard chain-rule backpropagation.
Surrogate gradient methods substitute a smooth continuous relaxation during the backward pass:
$$\frac{\partial S}{\partial U} \approx \frac{1}{(1 + \gamma |U - V_{\text{th}}|)^2} \quad \text{(Fast-Sigmoid Relaxation)}$$
allowing end-to-end gradient backpropagation through temporal spiking dynamics.
