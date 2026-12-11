"""Modified ("unfamiliar") versions of the canonical Gridworld for the bonus robustness test.

Agents are always *trained* on the canonical map. These variants are only used at
evaluation time to measure how the frozen policies cope with changes they never saw:

* ``slip_10`` / ``slip_20``  - stochastic dynamics: with probability ``p`` the chosen
  action is replaced by a uniformly random action (the agent "slips").
* ``random_start``           - every episode starts on a random walkable cell instead
  of ``(0, 0)`` (tests coverage of the state space, not just the training path).
* ``blocked_corridor``       - an extra obstacle at ``(4, 2)`` cuts the left-hand route
  to the goal that the trained agents use, so a detour through the right side is needed.

``VariantGridworldEnv`` keeps the exact same state encoding, action space and reward
rules as :class:`GridworldEnv`. Its transition model ``P`` is rebuilt to match the
variant (including slip probabilities), so a model-based planner such as Value
Iteration can *re-plan* on the changed game, while the model-free agents cannot.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from src.env.gridworld import (
    ACTION_DELTAS,
    OBSTACLES,
    GridworldEnv,
    RewardConfig,
    TransitionTable,
    _validate_int,
)

Cell = Tuple[int, int]

VARIANTS: Dict[str, Dict[str, Any]] = {
    "canonical": {
        "label": "Canonical map",
        "description": "The training environment, unchanged (reference).",
        "kwargs": {},
    },
    "slip_10": {
        "label": "Slippery 10%",
        "description": "With probability 0.10 the action is replaced by a random action.",
        "kwargs": {"slip_prob": 0.10},
    },
    "slip_20": {
        "label": "Slippery 20%",
        "description": "With probability 0.20 the action is replaced by a random action.",
        "kwargs": {"slip_prob": 0.20},
    },
    "random_start": {
        "label": "Random start",
        "description": "Each episode starts on a random walkable cell instead of (0, 0).",
        "kwargs": {"random_start": True},
    },
    "blocked_corridor": {
        "label": "Blocked corridor",
        "description": "Extra obstacle at (4, 2) blocks the left route to the goal.",
        "kwargs": {"extra_obstacles": [(4, 2)]},
    },
}


class VariantGridworldEnv(GridworldEnv):
    """Gridworld with optional slip noise, random starts and extra obstacles."""

    def __init__(
        self,
        slip_prob: float = 0.0,
        random_start: bool = False,
        extra_obstacles: Iterable[Cell] = (),
        max_steps: int = 60,
        reward_config: Optional[Union[RewardConfig, Dict[str, float]]] = None,
        **kwargs: Any,
    ) -> None:
        if not 0.0 <= float(slip_prob) <= 1.0:
            raise ValueError(f"slip_prob must be in [0, 1], got {slip_prob}")
        self.slip_prob: float = float(slip_prob)
        self.random_start: bool = bool(random_start)
        self.extra_obstacles: frozenset = frozenset(tuple(c) for c in extra_obstacles)
        super().__init__(max_steps=max_steps, reward_config=reward_config, **kwargs)
        if self.extra_obstacles:
            bad = self.extra_obstacles & ({self.start_pos, self.goal_pos} | set(self.collectibles))
            if bad:
                raise ValueError(f"Extra obstacles may not cover start/goal/collectibles: {bad}")
            self.obstacles = OBSTACLES | self.extra_obstacles
            if not self.is_goal_reachable():
                raise ValueError("Extra obstacles make the goal or a collectible unreachable")
        # Rebuild P so it reflects extra obstacles and slip probabilities.
        self.build_transition_model()

    # ------------------------------------------------------------------ model
    def build_transition_model(self) -> TransitionTable:
        """``P[s][a]`` with slip noise: (1-p) intended action + p * uniform random action."""
        p = getattr(self, "slip_prob", 0.0)
        transitions: TransitionTable = {}
        for state_id in range(self.num_states):
            transitions[state_id] = {}
            for action in range(self.num_actions):
                mix = [(action, 1.0 - p)] + [(b, p / self.num_actions) for b in range(self.num_actions)]
                outcomes: Dict[Tuple[int, float, bool], float] = {}
                for actual, prob in mix:
                    if prob <= 0.0:
                        continue
                    nxt, reward, terminal, _, _ = self._compute_transition(state_id, actual)
                    key = (nxt, reward, terminal)
                    outcomes[key] = outcomes.get(key, 0.0) + prob
                transitions[state_id][action] = [
                    (prob, nxt, reward, terminal) for (nxt, reward, terminal), prob in outcomes.items()
                ]
        self.verify_transition_model(transitions)
        self.P = transitions
        return transitions

    # ------------------------------------------------------------------ interaction
    def start_cells(self) -> List[Cell]:
        """Cells an episode may start on when ``random_start`` is enabled."""
        return sorted(
            cell
            for cell in self.reachable_cells()
            if cell != self.goal_pos and cell not in self.collectibles
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
        state, info = super().reset(seed=seed)
        if self.random_start:
            cells = self.start_cells()
            self._row, self._col = cells[int(self._np_random.integers(len(cells)))]
            state, info = self.get_state(), self._build_info()
        return state, info

    def step(self, action: Any) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        act = _validate_int(action, "action")
        if act not in ACTION_DELTAS:
            raise ValueError(f"action must be in 0..{self.num_actions - 1}, got {act}")
        slipped = False
        if (
            self.slip_prob > 0.0
            and not (self._terminated or self._truncated)
            and self._np_random.random() < self.slip_prob
        ):
            new_act = int(self._np_random.integers(self.num_actions))
            slipped = new_act != act
            act = new_act
        nxt, reward, terminated, truncated, info = super().step(act)
        info["slipped"] = slipped
        info["executed_action"] = act
        return nxt, reward, terminated, truncated, info


def make_env(
    variant: str = "canonical",
    max_steps: int = 60,
    reward_config: Optional[Union[RewardConfig, Dict[str, float]]] = None,
) -> GridworldEnv:
    """Build the canonical env (plain :class:`GridworldEnv`) or one of :data:`VARIANTS`."""
    if variant not in VARIANTS:
        raise KeyError(f"Unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    kwargs = VARIANTS[variant]["kwargs"]
    if not kwargs:
        return GridworldEnv(max_steps=max_steps, reward_config=reward_config)
    return VariantGridworldEnv(max_steps=max_steps, reward_config=reward_config, **kwargs)
