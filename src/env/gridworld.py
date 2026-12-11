"""Deterministic 6x6 Gridworld Markov Decision Process (MDP) environment...

Supports both model-based planning (via the explicit transition model ``P[s][a]``)
and model-free reinforcement learning (via the Gymnasium-style ``reset()`` and
``step()`` interface)  ...
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Tuple, Union

import numpy as np

# Grid geometry and canonical layout
GRID_ROWS: int = 6
GRID_COLS: int = 6
NUM_MASKS: int = 4  # 2-bit mask for two collectibles: 00, 01, 10, 11
NUM_STATES: int = GRID_ROWS * GRID_COLS * NUM_MASKS  # 144 states

START_POS: Tuple[int, int] = (0, 0)
GOAL_POS: Tuple[int, int] = (5, 5)
COLLECTIBLES: Dict[Tuple[int, int], int] = {
    (5, 0): 0,  # C0 -> bit 0 (mask value 1)
    (0, 5): 1,  # C1 -> bit 1 (mask value 2)
}
OBSTACLES: FrozenSet[Tuple[int, int]] = frozenset(
    {
        (0, 3),
        (1, 1),
        (1, 3),
        (2, 1),
        (3, 2),
        (3, 3),
        (4, 3),
        (4, 5),
        (5, 1),
    }
)

CANONICAL_MAP: Tuple[Tuple[str, ...], ...] = (
    ("S", ".", ".", "X", ".", "C1"),
    (".", "X", ".", "X", ".", "."),
    (".", "X", ".", ".", ".", "."),
    (".", ".", "X", "X", ".", "."),
    (".", ".", ".", "X", ".", "X"),
    ("C0", "X", ".", ".", ".", "G"),
)

# Discrete action definitions
LEFT: int = 0
DOWN: int = 1
RIGHT: int = 2
UP: int = 3
NUM_ACTIONS: int = 4

ACTION_NAMES: Dict[int, str] = {
    LEFT: "LEFT",
    DOWN: "DOWN",
    RIGHT: "RIGHT",
    UP: "UP",
}

ACTION_DELTAS: Dict[int, Tuple[int, int]] = {
    LEFT: (0, -1),
    DOWN: (1, 0),
    RIGHT: (0, 1),
    UP: (-1, 0),
}

Transition = Tuple[float, int, float, bool]
TransitionTable = Dict[int, Dict[int, List[Transition]]]
StateTuple = Tuple[int, int, int]


@dataclass(frozen=True)
class RewardConfig:
    """Configurable reward values shared across algorithms."""

    goal_reward: float = 10.0
    collectible_reward: float = 2.0
    step_reward: float = -0.1
    collision_reward: float = -0.5

    @classmethod
    def from_dict(cls, config: Dict[str, float]) -> "RewardConfig":
        """Create a RewardConfig from either full or short key names."""
        return cls(
            goal_reward=float(config.get("goal_reward", config.get("goal", 10.0))),
            collectible_reward=float(
                config.get("collectible_reward", config.get("collectible", 2.0))
            ),
            step_reward=float(config.get("step_reward", config.get("step", -0.1))),
            collision_reward=float(
                config.get("collision_reward", config.get("collision", -0.5))
            ),
        )


def _validate_int(value: Any, name: str) -> int:
    """Ensure value is a non-boolean integer and return it as Python int."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    return int(value)


class GridworldEnv:
    """Custom deterministic 6x6 Gridworld MDP environment.

    State is represented by ``(row, col, collected_mask)`` where ``collected_mask``
    is a 2-bit integer (``0..3``) tracking whether ``C0`` (bit 0) and ``C1`` (bit 1)
    have been collected during the current episode. Including the mask inside the
    state preserves the Markov property for single-use collectible rewards.
    """

    rows: int = GRID_ROWS
    cols: int = GRID_COLS
    num_masks: int = NUM_MASKS
    num_states: int = NUM_STATES
    num_actions: int = NUM_ACTIONS

    def __init__(
        self,
        max_steps: int = 60,
        goal_reward: float = 10.0,
        collectible_reward: float = 2.0,
        step_reward: float = -0.1,
        collision_reward: float = -0.5,
        reward_config: Optional[Union[RewardConfig, Dict[str, float]]] = None,
    ) -> None:
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}")

        if isinstance(reward_config, RewardConfig):
            rewards = reward_config
        elif isinstance(reward_config, dict):
            rewards = RewardConfig.from_dict(reward_config)
        else:
            rewards = RewardConfig(
                goal_reward=float(goal_reward),
                collectible_reward=float(collectible_reward),
                step_reward=float(step_reward),
                collision_reward=float(collision_reward),
            )

        self.max_steps: int = int(max_steps)
        self.rewards: RewardConfig = rewards
        self.goal_reward: float = rewards.goal_reward
        self.collectible_reward: float = rewards.collectible_reward
        self.step_reward: float = rewards.step_reward
        self.collision_reward: float = rewards.collision_reward

        self.start_pos: Tuple[int, int] = START_POS
        self.goal_pos: Tuple[int, int] = GOAL_POS
        self.collectibles: Dict[Tuple[int, int], int] = dict(COLLECTIBLES)
        self.obstacles: FrozenSet[Tuple[int, int]] = OBSTACLES

        self._row: int = self.start_pos[0]
        self._col: int = self.start_pos[1]
        self._collected_mask: int = 0
        self._step_count: int = 0
        self._terminated: bool = False
        self._truncated: bool = False
        self._seed: Optional[int] = None
        self._np_random: np.random.Generator = np.random.default_rng()

        self.P: TransitionTable = self.build_transition_model()

    @staticmethod
    def encode_state(
        row_or_state: Union[int, np.integer, StateTuple],
        col: Optional[Union[int, np.integer]] = None,
        collected_mask: Optional[Union[int, np.integer]] = None,
    ) -> int:
        """Encode ``(row, col, collected_mask)`` into an integer ID in ``0..143``.

        Accepts either ``encode_state(row, col, collected_mask)`` or a single
        3-tuple ``encode_state((row, col, collected_mask))``.
        """
        if col is None and collected_mask is None:
            if not isinstance(row_or_state, (tuple, list)) or len(row_or_state) != 3:
                raise ValueError(
                    "Expected (row, col, collected_mask) tuple when called with one argument"
                )
            row_val, col_val, mask_val = row_or_state
        elif col is not None and collected_mask is not None:
            row_val, col_val, mask_val = row_or_state, col, collected_mask
        else:
            raise ValueError(
                "Provide either (row, col, collected_mask) or a single 3-tuple state"
            )

        r = _validate_int(row_val, "row")
        c = _validate_int(col_val, "col")
        m = _validate_int(mask_val, "collected_mask")

        if not (0 <= r < GRID_ROWS):
            raise ValueError(f"row must be in 0..{GRID_ROWS - 1}, got {r}")
        if not (0 <= c < GRID_COLS):
            raise ValueError(f"col must be in 0..{GRID_COLS - 1}, got {c}")
        if not (0 <= m < NUM_MASKS):
            raise ValueError(f"collected_mask must be in 0..{NUM_MASKS - 1}, got {m}")

        return (r * GRID_COLS + c) * NUM_MASKS + m

    @staticmethod
    def decode_state(state_id: Union[int, np.integer]) -> StateTuple:
        """Decode an integer ``state_id`` in ``0..143`` into ``(row, col, collected_mask)``."""
        sid = _validate_int(state_id, "state_id")
        if not (0 <= sid < NUM_STATES):
            raise ValueError(f"state_id must be in 0..{NUM_STATES - 1}, got {sid}")

        collected_mask = sid % NUM_MASKS
        cell_index = sid // NUM_MASKS
        row = cell_index // GRID_COLS
        col = cell_index % GRID_COLS
        return (row, col, collected_mask)

    def _resolve_state(
        self, state: Optional[Union[int, np.integer, StateTuple]] = None
    ) -> StateTuple:
        """Normalize ``None``, ``state_id``, or ``(row, col, mask)`` into a state tuple."""
        if state is None:
            return (self._row, self._col, self._collected_mask)
        if isinstance(state, (tuple, list)):
            # Validate via encode_state round-trip
            sid = self.encode_state(tuple(state))  # type: ignore[arg-type]
            return self.decode_state(sid)
        return self.decode_state(state)

    def get_state(self) -> int:
        """Return the current encoded integer state ID."""
        return self.encode_state(self._row, self._col, self._collected_mask)

    def is_terminal(
        self, state: Optional[Union[int, np.integer, StateTuple]] = None
    ) -> bool:
        """Return True if ``state`` (or current state if None) is the goal terminal state."""
        row, col, _ = self._resolve_state(state)
        return (row, col) == self.goal_pos

    def _compute_transition(
        self, state_id: int, action: int
    ) -> Tuple[int, float, bool, bool, bool]:
        """Pure single-step transition kernel shared by ``step()`` and ``build_transition_model()``.

        Returns:
            ``(next_state_id, reward, is_terminal, collision, collected_new)``
        """
        row, col, mask = self.decode_state(state_id)

        # Terminal goal states are absorbing with zero reward.
        if (row, col) == self.goal_pos:
            return state_id, 0.0, True, False, False

        # Obstacle cells are unreachable; keep them as zero-reward self-loops in P
        # so Dynamic Programming value backups stay 0.0 on impassable cells.
        if (row, col) in self.obstacles:
            return state_id, 0.0, False, False, False

        dr, dc = ACTION_DELTAS[action]
        next_row, next_col = row + dr, col + dc

        # Boundary or obstacle collision leaves agent in place.
        if (
            not (0 <= next_row < self.rows and 0 <= next_col < self.cols)
            or (next_row, next_col) in self.obstacles
        ):
            return state_id, self.collision_reward, False, True, False

        # Goal transition terminates the episode.
        if (next_row, next_col) == self.goal_pos:
            next_id = self.encode_state(next_row, next_col, mask)
            return next_id, self.goal_reward, True, False, False

        # Collectible transition awards bonus only when collected for the first time.
        if (next_row, next_col) in self.collectibles:
            bit = 1 << self.collectibles[(next_row, next_col)]
            if (mask & bit) == 0:
                next_id = self.encode_state(next_row, next_col, mask | bit)
                return next_id, self.collectible_reward, False, False, True

        # Normal movement (including re-visiting an already-collected tile).
        next_id = self.encode_state(next_row, next_col, mask)
        return next_id, self.step_reward, False, False, False

    def build_transition_model(self) -> TransitionTable:
        """Construct explicit MDP transition dictionary ``P[state][action]``.

        Each entry is a list of ``(probability, next_state, reward, is_terminal)``
        tuples. Since the default Gridworld is deterministic, every list contains
        a single transition with probability ``1.0``.
        """
        transitions: TransitionTable = {}
        for state_id in range(self.num_states):
            transitions[state_id] = {}
            for action in range(self.num_actions):
                next_id, reward, terminal, _, _ = self._compute_transition(
                    state_id, action
                )
                transitions[state_id][action] = [(1.0, next_id, reward, terminal)]

        self.verify_transition_model(transitions)
        self.P = transitions
        return transitions

    def verify_transition_model(
        self, transitions: Optional[TransitionTable] = None
    ) -> None:
        """Assert structural validity and probability normalization for ``P``."""
        model = self.P if transitions is None else transitions
        assert len(model) == self.num_states, (
            f"Expected {self.num_states} states in P, got {len(model)}"
        )
        for state_id in range(self.num_states):
            assert state_id in model, f"Missing state {state_id} in P"
            assert len(model[state_id]) == self.num_actions, (
                f"Expected {self.num_actions} actions for state {state_id}"
            )
            for action in range(self.num_actions):
                assert action in model[state_id], (
                    f"Missing action {action} for state {state_id}"
                )
                outcomes = model[state_id][action]
                assert len(outcomes) >= 1, (
                    f"Empty transition list for state={state_id}, action={action}"
                )
                prob_sum = sum(entry[0] for entry in outcomes)
                assert abs(prob_sum - 1.0) < 1e-9, (
                    f"Probabilities for ({state_id}, {action}) sum to {prob_sum}, expected 1.0"
                )

    def _build_info(
        self,
        *,
        collision: bool = False,
        collected_new: bool = False,
        already_done: bool = False,
    ) -> Dict[str, Any]:
        """Create structured diagnostic info dictionary."""
        return {
            "position": (self._row, self._col),
            "collected_mask": self._collected_mask,
            "collectibles_count": bin(self._collected_mask).count("1"),
            "step_count": self._step_count,
            "collision": collision,
            "collected_new": collected_new,
            "reached_goal": self._terminated,
            "already_done": already_done,
        }

    def reset(self, seed: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
        """Reset the environment to ``(0, 0, 0)`` and return ``(state_id, info)``."""
        if seed is not None:
            self._seed = _validate_int(seed, "seed")
            self._np_random = np.random.default_rng(self._seed)

        self._row, self._col = self.start_pos
        self._collected_mask = 0
        self._step_count = 0
        self._terminated = False
        self._truncated = False

        return self.get_state(), self._build_info()

    def step(
        self, action: Union[int, np.integer]
    ) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        """Advance the environment by one discrete action.

        Returns:
            ``(next_state, reward, terminated, truncated, info)``
        """
        act = _validate_int(action, "action")
        if act not in ACTION_DELTAS:
            raise ValueError(f"action must be in 0..{self.num_actions - 1}, got {act}")

        if self._terminated or self._truncated:
            return (
                self.get_state(),
                0.0,
                self._terminated,
                self._truncated,
                self._build_info(already_done=True),
            )

        self._step_count += 1
        current_id = self.get_state()
        next_id, reward, terminal, collision, collected_new = self._compute_transition(
            current_id, act
        )

        self._row, self._col, self._collected_mask = self.decode_state(next_id)
        self._terminated = terminal
        # Reaching goal on the final allowed step counts as terminated, not truncated.
        if not self._terminated and self._step_count >= self.max_steps:
            self._truncated = True

        return (
            next_id,
            float(reward),
            self._terminated,
            self._truncated,
            self._build_info(collision=collision, collected_new=collected_new),
        )

    def reachable_cells(
        self, start: Optional[Tuple[int, int]] = None
    ) -> FrozenSet[Tuple[int, int]]:
        """Return all grid coordinates reachable from ``start`` via BFS."""
        origin = self.start_pos if start is None else start
        if origin in self.obstacles:
            return frozenset()

        visited = {origin}
        queue: deque[Tuple[int, int]] = deque([origin])
        while queue:
            r, c = queue.popleft()
            for dr, dc in ACTION_DELTAS.values():
                nr, nc = r + dr, c + dc
                if (
                    0 <= nr < self.rows
                    and 0 <= nc < self.cols
                    and (nr, nc) not in self.obstacles
                    and (nr, nc) not in visited
                ):
                    visited.add((nr, nc))
                    queue.append((nr, nc))
        return frozenset(visited)

    def is_connected(self) -> bool:
        """Verify that every non-obstacle cell (including goal and collectibles) is connected."""
        walkable = {
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.obstacles
        }
        return self.reachable_cells() == walkable

    def is_goal_reachable(self) -> bool:
        """Return True if the goal and all collectibles are reachable from start."""
        reachable = self.reachable_cells()
        return self.goal_pos in reachable and all(
            pos in reachable for pos in self.collectibles
        )

    def render(self, mode: str = "ansi") -> str:
        """Render the current 6x6 Gridworld state as text.

        Args:
            mode: ``"ansi"`` returns the formatted string; ``"human"`` prints and returns it.
        """
        if mode not in ("ansi", "human"):
            raise ValueError(
                f"Unsupported render mode {mode!r}; expected 'ansi' or 'human'"
            )

        lines: List[str] = []
        for r in range(self.rows):
            row_tokens: List[str] = []
            for c in range(self.cols):
                pos = (r, c)
                if pos == (self._row, self._col):
                    token = "A*" if pos == self.goal_pos else "A"
                elif pos in self.obstacles:
                    token = "X"
                elif pos == self.goal_pos:
                    token = "G"
                elif pos in self.collectibles:
                    cid = self.collectibles[pos]
                    bit = 1 << cid
                    token = "." if (self._collected_mask & bit) else f"C{cid}"
                elif pos == self.start_pos:
                    token = "S"
                else:
                    token = "."
                row_tokens.append(f"{token:<2}")
            lines.append(" ".join(row_tokens).rstrip())

        c0_status = "yes" if (self._collected_mask & 1) else "no"
        c1_status = "yes" if (self._collected_mask & 2) else "no"
        if self._terminated:
            status = "TERMINATED"
        elif self._truncated:
            status = "TRUNCATED"
        else:
            status = "ACTIVE"

        lines.append(
            f"Step: {self._step_count}/{self.max_steps} | "
            f"Pos: ({self._row}, {self._col}) | "
            f"Mask: {self._collected_mask:02b} (C0: {c0_status}, C1: {c1_status}) | "
            f"Status: {status}"
        )
        output = "\n".join(lines)
        if mode == "human":
            print(output)
        return output
