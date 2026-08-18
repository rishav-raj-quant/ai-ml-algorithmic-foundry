r"""
Unit Tests for 05_reinforcement_learning suite.
"""

import numpy as np
import pytest

from reinforcement_learning.tabular_mdp import ValueIteration, PolicyIteration, TabularQLearning, SarsaAgent
from reinforcement_learning.deep_q_network import DeepQNetworkAgent, ReplayBuffer
from reinforcement_learning.policy_gradients import REINFORCEAgent, ActorCriticA2C, ProximalPolicyOptimization


def test_tabular_value_and_policy_iteration():
    # Simple 2-state MDP
    n_s, n_a = 2, 2
    # Transition P(s' | s, a)
    P = np.zeros((n_s, n_a, n_s))
    P[0, 0] = [0.8, 0.2]
    P[0, 1] = [0.1, 0.9]
    P[1, 0] = [0.9, 0.1]
    P[1, 1] = [0.2, 0.8]
    # Rewards R(s, a, s')
    R = np.zeros((n_s, n_a, n_s))
    R[0, 1, 1] = 10.0
    R[1, 0, 0] = 5.0

    vi = ValueIteration(n_states=n_s, n_actions=n_a, gamma=0.9)
    v_opt, pi_vi = vi.solve(P, R)
    assert len(v_opt) == 2
    assert np.all(v_opt >= 0)

    pi_solver = PolicyIteration(n_states=n_s, n_actions=n_a, gamma=0.9)
    v_pi, pi_pol = pi_solver.solve(P, R)
    assert np.array_equal(pi_vi, pi_pol)


def test_tabular_q_learning():
    agent = TabularQLearning(n_states=3, n_actions=2, lr=0.2, gamma=0.9)
    # Simulate simple trajectory: (0, 1, +1.0, 1, False)
    agent.update(s=0, a=1, r=1.0, s_next=1, done=False)
    assert agent.Q[0, 1] > 0.0


def test_dqn_agent_step():
    agent = DeepQNetworkAgent(state_dim=4, action_dim=2, seed=42)
    state = np.array([0.1, -0.2, 0.5, 0.0])
    action = agent.select_action(state)
    assert action in (0, 1)

    # Push experiences into replay buffer
    for _ in range(50):
        s = np.random.normal(0, 1, 4)
        a = np.random.randint(0, 2)
        r = float(np.random.normal(1, 0.1))
        s_next = s + 0.1
        agent.replay_buffer.push(s, a, r, s_next, False)

    loss = agent.train_step(batch_size=16)
    assert isinstance(loss, float)
    assert loss >= 0.0


def test_ppo_gae_and_update():
    ppo = ProximalPolicyOptimization(state_dim=4, action_dim=2, seed=42)
    states = np.random.normal(0, 1, size=(20, 4))
    actions = np.random.randint(0, 2, size=20)
    rewards = np.random.normal(1.0, 0.2, size=20)
    values = np.random.normal(0.5, 0.1, size=20)
    dones = np.zeros(20)

    advantages = ppo.compute_gae(rewards, values, dones)
    assert len(advantages) == 20

    probs = ppo.get_action_probs(states)
    old_log_probs = np.log(probs[np.arange(20), actions])
    loss = ppo.update_policy(states, actions, old_log_probs, advantages, n_epochs=2)
    assert isinstance(loss, float)
