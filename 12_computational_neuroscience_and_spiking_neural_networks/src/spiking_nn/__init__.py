r"""
Computational Neuroscience & Spiking Neural Networks Suite: Hodgkin-Huxley, Izhikevich, STDP & Surrogate Gradients.
"""

from .neuron_models import HodgkinHuxleyNeuron, IzhikevichNeuron, LeakyIntegrateAndFire
from .synaptic_plasticity import SpikeTimingDependentPlasticity, BCMSynapticPlasticity
from .surrogate_gradients import SpikingDenseLayer, SurrogateGradientSNN

__all__ = [
    "HodgkinHuxleyNeuron",
    "IzhikevichNeuron",
    "LeakyIntegrateAndFire",
    "SpikeTimingDependentPlasticity",
    "BCMSynapticPlasticity",
    "SpikingDenseLayer",
    "SurrogateGradientSNN",
]
