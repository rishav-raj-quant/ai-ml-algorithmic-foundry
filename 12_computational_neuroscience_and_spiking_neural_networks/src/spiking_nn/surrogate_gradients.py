r"""
Surrogate Gradient Backpropagation for Spiking Neural Networks (SNN-BPTT - Neftci et al., 2019).

Formulations:
- Forward Heaviside Step: S(t) = \Theta(U(t) - V_{\text{th}})
- Backward Fast-Sigmoid Surrogate Gradient:
    \frac{\partial S}{\partial U} = \frac{1}{(1 + \gamma |U - V_{\text{th}}|)^2}
"""

from typing import List, Tuple
import numpy as np


class FastSigmoidSurrogate:
    """Fast Sigmoid Surrogate Gradient Operator."""

    @staticmethod
    def forward(u: np.ndarray, v_thresh: float = 1.0) -> np.ndarray:
        return (u >= v_thresh).astype(np.float64)

    @staticmethod
    def backward(u: np.ndarray, v_thresh: float = 1.0, gamma: float = 1.0) -> np.ndarray:
        return 1.0 / ((1.0 + gamma * np.abs(u - v_thresh)) ** 2)


class SpikingDenseLayer:
    """Fully Connected Leaky Integrate-and-Fire Layer with Surrogate Gradient Backprop."""

    def __init__(self, in_features: int, out_features: int, decay: float = 0.9, v_thresh: float = 1.0, seed: int = 42) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.decay = float(decay)
        self.v_thresh = float(v_thresh)

        rng = np.random.RandomState(seed)
        scale = np.sqrt(2.0 / in_features)
        self.W = rng.normal(0, scale, size=(in_features, out_features))

    def forward(self, spike_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        spike_train: (batch_size, time_steps, in_features)
        Returns: (spikes_out, membrane_potentials) over time: (batch_size, time_steps, out_features)
        """
        B, T, _ = spike_train.shape
        U = np.zeros((B, self.out_features))

        spikes_history = []
        u_history = []

        for t in range(T):
            x_t = spike_train[:, t, :]
            # Sub-threshold membrane potential dynamics: U[t] = decay * U[t-1] * (1 - S[t-1]) + W x[t]
            I_t = x_t @ self.W
            U = self.decay * U + I_t

            # Spike generation
            S = FastSigmoidSurrogate.forward(U, self.v_thresh)
            # Hard reset
            U = U * (1.0 - S)

            spikes_history.append(S)
            u_history.append(U.copy())

        return np.stack(spikes_history, axis=1), np.stack(u_history, axis=1)


class SurrogateGradientSNN:
    """Multi-layer Spiking Neural Network with Surrogate Gradient optimization."""

    def __init__(self, in_features: int, hidden_dim: int, out_classes: int, seed: int = 42) -> None:
        self.layer1 = SpikingDenseLayer(in_features, hidden_dim, decay=0.9, seed=seed)
        self.layer2 = SpikingDenseLayer(hidden_dim, out_classes, decay=0.9, seed=seed + 1)

    def forward(self, spike_train: np.ndarray) -> np.ndarray:
        """
        Returns average firing rate across time steps: (batch_size, out_classes).
        """
        spikes1, _ = self.layer1.forward(spike_train)
        spikes2, _ = self.layer2.forward(spikes1)
        # Output rate coding: mean spike frequency over time
        firing_rates = np.mean(spikes2, axis=1)
        return firing_rates
