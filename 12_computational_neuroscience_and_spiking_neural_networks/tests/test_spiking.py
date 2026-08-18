r"""
Unit Tests for 12_computational_neuroscience_and_spiking_neural_networks suite.
"""

import numpy as np
import pytest

from spiking_nn.neuron_models import HodgkinHuxleyNeuron, IzhikevichNeuron, LeakyIntegrateAndFire
from spiking_nn.synaptic_plasticity import SpikeTimingDependentPlasticity, BCMSynapticPlasticity
from spiking_nn.surrogate_gradients import FastSigmoidSurrogate, SpikingDenseLayer, SurrogateGradientSNN


def test_biophysical_neuron_models():
    # Hodgkin-Huxley simulation with injected current
    hh = HodgkinHuxleyNeuron()
    for _ in range(50):
        V, m, h, n = hh.step(I_inj=10.0, dt=0.01)
    assert not np.isnan(V)

    # Izhikevich neuron firing
    izh = IzhikevichNeuron()
    spikes = []
    for _ in range(100):
        v, did_spike = izh.step(I=10.0, dt=0.5)
        if did_spike:
            spikes.append(v)
    assert len(spikes) > 0 # Successfully generated spikes

    # Leaky Integrate-and-Fire
    lif = LeakyIntegrateAndFire()
    lif_spikes = 0
    for _ in range(50):
        _, spiked = lif.step(I_inj=30.0, dt=1.0)
        if spiked:
            lif_spikes += 1
    assert lif_spikes > 0


def test_synaptic_plasticity_stdp_and_bcm():
    stdp = SpikeTimingDependentPlasticity(A_plus=0.01, A_minus=0.01)
    # Causal pre before post => Long Term Potentiation (> 0)
    dw_ltp = stdp.compute_weight_change(t_pre=10.0, t_post=15.0)
    assert dw_ltp > 0.0

    # Anti-causal post before pre => Long Term Depression (< 0)
    dw_ltd = stdp.compute_weight_change(t_pre=20.0, t_post=15.0)
    assert dw_ltd < 0.0

    # BCM plasticity
    bcm = BCMSynapticPlasticity(lr=0.01)
    w = np.array([0.5, 0.5])
    x = np.array([1.0, 0.0])
    w_new = bcm.step(w, x)
    assert len(w_new) == 2


def test_surrogate_gradients_and_snn():
    u = np.array([0.5, 1.0, 1.5])
    grad = FastSigmoidSurrogate.backward(u, v_thresh=1.0)
    assert grad.shape == (3,)
    assert grad[1] == 1.0 # Peak at threshold

    # SNN Multi-layer Forward
    snn = SurrogateGradientSNN(in_features=4, hidden_dim=8, out_classes=2, seed=42)
    # Input spike train: (batch=3, timesteps=10, in_features=4)
    spike_input = (np.random.rand(3, 10, 4) > 0.7).astype(float)
    firing_rates = snn.forward(spike_input)
    assert firing_rates.shape == (3, 2)
    assert np.all(firing_rates >= 0.0)
