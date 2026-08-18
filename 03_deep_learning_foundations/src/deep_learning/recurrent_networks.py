r"""
Vectorized Recurrent Neural Network Architectures: LSTM & GRU Cells.
"""

from typing import Tuple
import numpy as np


class LSTMCell:
    r"""
    Long Short-Term Memory (LSTM) Cell:
        f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f)
        i_t = \sigma(W_i x_t + U_i h_{t-1} + b_i)
        \tilde{C}_t = \tanh(W_c x_t + U_c h_{t-1} + b_c)
        C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t
        o_t = \sigma(W_o x_t + U_o h_{t-1} + b_o)
        h_t = o_t \odot \tanh(C_t)
    """

    def __init__(self, input_size: int, hidden_size: int, seed: int = 42) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        rng = np.random.RandomState(seed)

        # Combined weight matrix for 4 gates: [f, i, c, o]
        scale = 1.0 / np.sqrt(hidden_size)
        self.W = rng.uniform(-scale, scale, size=(input_size, 4 * hidden_size))
        self.U = rng.uniform(-scale, scale, size=(hidden_size, 4 * hidden_size))
        self.b = np.zeros(4 * hidden_size)
        # Forget gate bias initialization to 1.0 (Jozefowicz et al.)
        self.b[:hidden_size] = 1.0

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(- np.clip(x, -20.0, 20.0)))

    def step(
        self,
        x_t: np.ndarray,
        h_prev: np.ndarray,
        c_prev: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Executes single recurrent timestep.
        x_t: (batch_size, input_size)
        h_prev, c_prev: (batch_size, hidden_size)
        """
        gates = x_t @ self.W + h_prev @ self.U + self.b
        H = self.hidden_size

        f = self._sigmoid(gates[:, :H])
        i = self._sigmoid(gates[:, H:2*H])
        c_tilde = np.tanh(gates[:, 2*H:3*H])
        o = self._sigmoid(gates[:, 3*H:4*H])

        c_curr = f * c_prev + i * c_tilde
        h_curr = o * np.tanh(c_curr)

        return h_curr, c_curr


class GRUCell:
    r"""
    Gated Recurrent Unit (GRU) Cell:
        z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z)  (update gate)
        r_t = \sigma(W_r x_t + U_r h_{t-1} + b_r)  (reset gate)
        \tilde{h}_t = \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h)
        h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
    """

    def __init__(self, input_size: int, hidden_size: int, seed: int = 42) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        rng = np.random.RandomState(seed)

        scale = 1.0 / np.sqrt(hidden_size)
        self.W_z = rng.uniform(-scale, scale, size=(input_size, hidden_size))
        self.U_z = rng.uniform(-scale, scale, size=(hidden_size, hidden_size))
        self.b_z = np.zeros(hidden_size)

        self.W_r = rng.uniform(-scale, scale, size=(input_size, hidden_size))
        self.U_r = rng.uniform(-scale, scale, size=(hidden_size, hidden_size))
        self.b_r = np.zeros(hidden_size)

        self.W_h = rng.uniform(-scale, scale, size=(input_size, hidden_size))
        self.U_h = rng.uniform(-scale, scale, size=(hidden_size, hidden_size))
        self.b_h = np.zeros(hidden_size)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(- np.clip(x, -20.0, 20.0)))

    def step(self, x_t: np.ndarray, h_prev: np.ndarray) -> np.ndarray:
        z = self._sigmoid(x_t @ self.W_z + h_prev @ self.U_z + self.b_z)
        r = self._sigmoid(x_t @ self.W_r + h_prev @ self.U_r + self.b_r)
        h_tilde = np.tanh(x_t @ self.W_h + (r * h_prev) @ self.U_h + self.b_h)
        h_curr = (1.0 - z) * h_prev + z * h_tilde
        return h_curr
