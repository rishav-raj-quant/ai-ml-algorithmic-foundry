r"""
Monte Carlo Tree Search (MCTS) with Upper Confidence Bounds for Trees (UCT).

UCT Selection Formula:
    \operatorname{UCT}(s, a) = Q(s, a) + c \sqrt{\frac{\ln N(s)}{N(s, a)}}
"""

from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np


class MCTSNode:
    """Search tree node for MCTS."""

    def __init__(self, state, parent: Optional["MCTSNode"] = None, action_taken: Optional[int] = None) -> None:
        self.state = state
        self.parent = parent
        self.action_taken = action_taken
        self.children: List["MCTSNode"] = []
        self.visits = 0
        self.value_sum = 0.0

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else 0.0

    def is_fully_expanded(self, num_actions: int) -> bool:
        return len(self.children) == num_actions


class MonteCarloTreeSearch:
    """MCTS Solver executing Selection, Expansion, Simulation & Backpropagation."""

    def __init__(self, exploration_constant: float = 1.414, n_simulations: int = 200, seed: int = 42) -> None:
        self.c = float(exploration_constant)
        self.n_sims = int(n_simulations)
        self.rng = np.random.RandomState(seed)

    def select_uct(self, node: MCTSNode) -> MCTSNode:
        """Selects child node maximizing UCT metric."""
        best_child = None
        best_uct = -np.inf
        log_n = np.log(max(node.visits, 1))

        for child in node.children:
            if child.visits == 0:
                return child
            uct_score = child.q_value + self.c * np.sqrt(log_n / child.visits)
            if uct_score > best_uct:
                best_uct = uct_score
                best_child = child

        return best_child if best_child is not None else node.children[0]

    def search(
        self,
        root_state,
        get_legal_actions_fn: Callable[[any], List[int]],
        step_fn: Callable[[any, int], Tuple[any, float, bool]],
        rollout_policy_fn: Optional[Callable[[any], int]] = None,
    ) -> int:
        """
        Executes MCTS simulations and returns the most visited root action.
        """
        root = MCTSNode(state=root_state)
        legal_actions = get_legal_actions_fn(root_state)

        for _ in range(self.n_sims):
            # 1. Selection
            node = root
            while node.is_fully_expanded(len(get_legal_actions_fn(node.state))) and len(node.children) > 0:
                node = self.select_uct(node)

            # 2. Expansion
            curr_actions = get_legal_actions_fn(node.state)
            expanded_actions = [child.action_taken for child in node.children]
            unexpanded = [a for a in curr_actions if a not in expanded_actions]

            if unexpanded:
                action = self.rng.choice(unexpanded)
                next_state, reward, done = step_fn(node.state, action)
                child_node = MCTSNode(state=next_state, parent=node, action_taken=action)
                node.children.append(child_node)
                node = child_node
            else:
                reward = 0.0
                done = True

            # 3. Simulation (Rollout)
            sim_state = node.state
            sim_done = done
            accum_reward = reward
            rollout_steps = 0

            while not sim_done and rollout_steps < 20:
                acts = get_legal_actions_fn(sim_state)
                if not acts:
                    break
                a = rollout_policy_fn(sim_state) if rollout_policy_fn else self.rng.choice(acts)
                sim_state, r, sim_done = step_fn(sim_state, a)
                accum_reward += r
                rollout_steps += 1

            # 4. Backpropagation
            curr: Optional[MCTSNode] = node
            while curr is not None:
                curr.visits += 1
                curr.value_sum += accum_reward
                curr = curr.parent

        # Select action with maximum visit count from root
        most_visited = max(root.children, key=lambda c: c.visits)
        return most_visited.action_taken
