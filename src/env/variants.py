"""Held-out unseen environment variants for the AIE322 Bonus Robustness Challenge (§6).

Agents are trained strictly on the canonical 6x6 Gridworld (:class:`GridworldEnv`).
At evaluation time, frozen policies are tested—without retraining, fine-tuning, or
re-planning—on three controlled, **single-factor** held-out variants:

1. ``variant_start_dist``      (Factor i: Starting-State Distribution)
   Uniform random valid non-terminal walkable start cell instead of ``(0, 0)``.
   Transition dynamics and reward schedule remain identical to canonical.

2. ``variant_transition_slip`` (Factor ii: Transition Dynamics)
   Stochastic action slip (``slip_prob = 0.20``): with probability ``0.80`` the
   intended action executes; with probability ``0.20`` a uniformly random action
   executes instead. Start cell ``(0, 0)`` and rewards remain canonical.

3. ``variant_reward_shift``    (Factor iii: Reward Schedule)
   Reduced collectible bonus (``collectible_reward = 0.0`` instead of ``+2.0``;
   goal ``+10.0``, step ``-0.1``, collision ``-0.5`` unchanged). Start cell
   ``(0, 0)`` and deterministic transitions remain canonical.

All variants preserve the exact 144-state observation encoding, 4-action space,
``max_steps = 60`` horizon, and terminal goal success rule (``terminated == True``
at ``(5, 5)``). Extra interactive sandbox presets (``slip_10``, ``blocked_corridor``)
are also retained for live Pygame Studio demonstrations.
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

# Official Bonus Challenge (§6) evaluation conditions: baseline + 3 single-factor variants.
BONUS_CONDITIONS: Tuple[str, ...] = (
    "original_baseline",
    "variant_start_dist",
    "variant_transition_slip",
    "variant_reward_shift",
)

VARIANTS: Dict[str, Dict[str, Any]] = {
    # ---- Official Section 6 Bonus Conditions ----
    "original_baseline": {
        "label": "Original Baseline",
        "short_label": "Baseline",
        "changed_factor": "None (canonical training environment)",
        "description": "Original deterministic 6x6 Gridworld, fixed start (0,0), canonical rewards.",
        "official_bonus": True,
        "kwargs": {},
    },
    "variant_start_dist": {
        "label": "Variant 1: Start Shift",
        "short_label": "V1: Start Dist",
        "changed_factor": "Starting-state distribution (uniform random valid walkable start)",
        "description": "Start sampled uniformly from valid non-terminal walkable cells; dynamics & rewards unchanged.",
        "official_bonus": True,
        "kwargs": {"random_start": True},
    },
    "variant_transition_slip": {
        "label": "Variant 2: Slippery (20%)",
        "short_label": "V2: Slip 20%",
        "changed_factor": "Transition dynamics (20% stochastic action slip)",
        "description": "With p=0.20 the action is replaced by a uniform random action; start & rewards unchanged.",
        "official_bonus": True,
        "kwargs": {"slip_prob": 0.20},
    },
    "variant_reward_shift": {
        "label": "Variant 3: Reward Shift (C=0)",
        "short_label": "V3: Reward (C=0)",
        "changed_factor": "Reward schedule (collectible_reward reduced from +2.0 to 0.0)",
        "description": "Collectible bonus reduced from +2.0 to 0.0; start (0,0) & deterministic dynamics unchanged.",
        "official_bonus": True,
        "kwargs": {
            "reward_config": {
                "goal_reward": 10.0,
                "collectible_reward": 0.0,
                "step_reward": -0.1,
                "collision_reward": -0.5,
            }
        },
    },
    # ---- Backward-compatible aliases & Pygame sandbox presets ----
    "canonical": {
        "label": "Canonical map",
        "short_label": "Canonical",
        "changed_factor": "None",
        "description": "The canonical training environment, unchanged.",
        "official_bonus": False,
        "kwargs": {},
    },
    "random_start": {
        "label": "Random start",
        "short_label": "Random Start",
        "changed_factor": "Starting-state distribution",
        "description": "Each episode starts on a random walkable cell instead of (0, 0).",
        "official_bonus": False,
        "kwargs": {"random_start": True},
    },
    "slip_10": {
        "label": "Slippery 10%",
        "short_label": "Slip 10%",
        "changed_factor": "Transition dynamics (p=0.10)",
        "description": "With probability 0.10 the action is replaced by a random action.",
        "official_bonus": False,
        "kwargs": {"slip_prob": 0.10},
    },
    "slip_20": {
        "label": "Slippery 20%",
        "short_label": "Slip 20%",
        "changed_factor": "Transition dynamics (p=0.20)",
        "description": "With probability 0.20 the action is replaced by a random action.",
        "official_bonus": False,
        "kwargs": {"slip_prob": 0.20},
    },
    "blocked_corridor": {
        "label": "Blocked corridor (4,2)",
        "short_label": "Blocked (4,2)",
        "changed_factor": "Layout obstacle at (4,2) (sandbox preset)",
        "description": "Extra obstacle at (4, 2) blocks the southern corridor to the goal.",
        "official_bonus": False,
        "kwargs": {"extra_obstacles": [(4, 2)]},
    },
}


class VariantGridworldEnv(GridworldEnv):
    """Gridworld supporting single-factor unseen perturbations (start, slip, rewards, walls)."""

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
        # Rebuild P so it reflects extra obstacles, reward overrides, and slip probabilities.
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
        """Valid non-terminal walkable cells sampled when ``random_start`` is enabled."""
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
    variant: str = "original_baseline",
    max_steps: int = 60,
    reward_config: Optional[Union[RewardConfig, Dict[str, float]]] = None,
) -> GridworldEnv:
    """Build the canonical env or one of the configured variants in :data:`VARIANTS`."""
    if variant not in VARIANTS:
        raise KeyError(f"Unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    kwargs = dict(VARIANTS[variant]["kwargs"])
    variant_rc = kwargs.pop("reward_config", None)
    effective_rc = variant_rc if variant_rc is not None else reward_config
    if not kwargs and effective_rc is None:
        return GridworldEnv(max_steps=max_steps)
    if not kwargs:
        return GridworldEnv(max_steps=max_steps, reward_config=effective_rc)
    return VariantGridworldEnv(max_steps=max_steps, reward_config=effective_rc, **kwargs)
