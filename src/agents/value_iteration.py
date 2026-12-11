"""Dynamic Programming Value Iteration solver implemented from scratch in NumPy...

Uses the explicit transition model ``P[state][action]`` exposed by
``GridworldEnv`` to compute the optimal state-value function ``V*(s)``,
action-value function ``Q*(s, a)``, and deterministic optimal policy ``pi*(s)``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.env.gridworld import ACTION_NAMES, GridworldEnv, TransitionTable


def _extract_transition_table(
    env: Optional[Any], P: Optional[TransitionTable]
) -> Optional[TransitionTable]:
    """Resolve transition model ``P[s][a]`` from either an explicit table or env."""
    if P is not None:
        return P
    if env is None:
        return None
    if isinstance(env, dict):
        return env
    if hasattr(env, "P") and env.P is not None:
        return env.P
    if hasattr(env, "build_transition_model"):
        return env.build_transition_model()
    raise TypeError(
        "Expected a transition dictionary P or an environment with .P / .build_transition_model()"
    )


class ValueIterationAgent:
    """Model-based Dynamic Programming agent using Value Iteration.

    Implements the Bellman optimality backup:
        Q(s, a) = sum_{s'} P(s'|s, a) * [r + gamma * (1 - is_terminal) * V(s')]
        V_{k+1}(s) = max_a Q(s, a)
    """

    def __init__(
        self,
        env: Optional[Any] = None,
        gamma: float = 0.99,
        theta: float = 1e-6,
        max_iterations: int = 10_000,
        P: Optional[TransitionTable] = None,
    ) -> None:
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma must be in [0.0, 1.0], got {gamma}")
        if theta <= 0.0:
            raise ValueError(f"theta must be positive, got {theta}")
        if max_iterations <= 0:
            raise ValueError(f"max_iterations must be positive, got {max_iterations}")

        self.env = None if isinstance(env, dict) else env
        self.P: Optional[TransitionTable] = _extract_transition_table(env, P)
        self.gamma: float = float(gamma)
        self.theta: float = float(theta)
        self.max_iterations: int = int(max_iterations)

        if self.P is not None:
            self._init_tables_from_P(self.P)
        else:
            self.num_states: int = 0
            self.num_actions: int = 0
            self.V: np.ndarray = np.empty(0, dtype=np.float64)
            self.Q: np.ndarray = np.empty((0, 0), dtype=np.float64)
            self.policy: np.ndarray = np.empty(0, dtype=np.int64)

        self.deltas: List[float] = []
        self.iterations: int = 0
        self.converged: bool = False
        self.train_time_sec: float = 0.0

    def _init_tables_from_P(self, transitions: TransitionTable) -> None:
        """Validate transition table shape and initialize V, Q, and policy arrays."""
        if not transitions:
            raise ValueError("Transition model P must not be empty")
        self.num_states = len(transitions)
        first_state = next(iter(transitions))
        self.num_actions = len(transitions[first_state])
        if self.num_actions <= 0:
            raise ValueError("Transition model P must define at least one action")

        for state in range(self.num_states):
            if state not in transitions:
                raise KeyError(f"Transition model P is missing state {state}")
            if len(transitions[state]) != self.num_actions:
                raise ValueError(
                    f"State {state} has {len(transitions[state])} actions, expected {self.num_actions}"
                )
            for action in range(self.num_actions):
                if action not in transitions[state]:
                    raise KeyError(
                        f"Transition model P is missing action {action} for state {state}"
                    )

        self.V = np.zeros(self.num_states, dtype=np.float64)
        self.Q = np.zeros((self.num_states, self.num_actions), dtype=np.float64)
        self.policy = np.zeros(self.num_states, dtype=np.int64)

    def _ensure_transition_model(self) -> TransitionTable:
        """Return validated transition model or raise if none was provided."""
        if self.P is None:
            raise RuntimeError(
                "No transition model P available. Pass env or P to ValueIterationAgent."
            )
        return self.P

    def compute_action_values(
        self, values: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Compute action-value matrix ``Q(s, a)`` from a state-value vector ``V``."""
        P = self._ensure_transition_model()
        v_arr = self.V if values is None else np.asarray(values, dtype=np.float64)
        q_values = np.zeros((self.num_states, self.num_actions), dtype=np.float64)

        for state in range(self.num_states):
            for action in range(self.num_actions):
                expected_return = 0.0
                for prob, next_state, reward, is_terminal in P[state][action]:
                    # Never bootstrap past terminal transitions.
                    bootstrap = 0.0 if is_terminal else self.gamma * v_arr[next_state]
                    expected_return += prob * (reward + bootstrap)
                q_values[state, action] = expected_return

        return q_values

    def extract_policy(self, values: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute ``Q(s, a)`` and extract the deterministic greedy policy ``pi*(s)``."""
        self.Q = self.compute_action_values(values)
        self.policy = np.argmax(self.Q, axis=1).astype(np.int64)
        return self.policy.copy()

    def solve(self) -> Dict[str, Any]:
        """Run synchronous Value Iteration until convergence or ``max_iterations``."""
        self._ensure_transition_model()
        self.V = np.zeros(self.num_states, dtype=np.float64)
        self.deltas = []
        self.iterations = 0
        self.converged = False

        start_time = time.perf_counter()

        for iteration in range(1, self.max_iterations + 1):
            q_next = self.compute_action_values(self.V)
            v_next = np.max(q_next, axis=1)
            delta = float(np.max(np.abs(v_next - self.V)))

            self.V = v_next
            self.deltas.append(delta)
            self.iterations = iteration

            if delta < self.theta:
                self.converged = True
                break

        self.extract_policy(self.V)
        self.train_time_sec = float(time.perf_counter() - start_time)

        return {
            "V": self.V.copy(),
            "Q": self.Q.copy(),
            "policy": self.policy.copy(),
            "deltas": list(self.deltas),
            "iterations": self.iterations,
            "converged": self.converged,
            "train_time_sec": self.train_time_sec,
            "final_delta": self.deltas[-1] if self.deltas else 0.0,
        }

    def select_action(
        self,
        state: Union[int, np.integer, Tuple[int, int, int]],
        deterministic: bool = True,
    ) -> int:
        """Select the greedy optimal action for ``state``.

        Note: ``deterministic`` is accepted for interface parity with model-free
        agents; Value Iteration always follows the extracted optimal policy.
        """
        del deterministic  # Policy from Value Iteration is deterministic.
        if self.policy.size == 0:
            raise RuntimeError("Policy is empty. Call solve() or load() first.")

        if isinstance(state, (tuple, list)):
            if self.env is not None and hasattr(self.env, "encode_state"):
                state_id = int(self.env.encode_state(tuple(state)))
            else:
                state_id = GridworldEnv.encode_state(tuple(state))  # type: ignore[arg-type]
        elif isinstance(state, bool) or not isinstance(state, (int, np.integer)):
            raise ValueError(f"state must be an integer ID, got {type(state).__name__}")
        else:
            state_id = int(state)

        if not (0 <= state_id < self.num_states):
            raise ValueError(
                f"state must be in 0..{self.num_states - 1}, got {state_id}"
            )
        return int(self.policy[state_id])

    def save(self, path: Union[str, Path]) -> Path:
        """Save value function, Q-table, policy, and convergence metadata to ``.npz``."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "wb") as handle:
            np.savez(
                handle,
                V=self.V,
                Q=self.Q,
                policy=self.policy,
                deltas=np.asarray(self.deltas, dtype=np.float64),
                gamma=np.asarray(self.gamma, dtype=np.float64),
                theta=np.asarray(self.theta, dtype=np.float64),
                max_iterations=np.asarray(self.max_iterations, dtype=np.int64),
                iterations=np.asarray(self.iterations, dtype=np.int64),
                converged=np.asarray(self.converged, dtype=bool),
                train_time_sec=np.asarray(self.train_time_sec, dtype=np.float64),
            )
        return filepath

    def load(self, path: Union[str, Path]) -> "ValueIterationAgent":
        """Load saved value function, Q-table, policy, and metadata from ``.npz``."""
        filepath = Path(path)
        with np.load(filepath, allow_pickle=False) as data:
            self.V = np.asarray(data["V"], dtype=np.float64)
            self.Q = np.asarray(data["Q"], dtype=np.float64)
            self.policy = np.asarray(data["policy"], dtype=np.int64)
            self.deltas = [float(x) for x in data["deltas"].tolist()]
            self.gamma = float(data["gamma"])
            self.theta = float(data["theta"])
            self.max_iterations = int(data["max_iterations"])
            self.iterations = int(data["iterations"])
            self.converged = bool(data["converged"])
            self.train_time_sec = float(data["train_time_sec"])

        self.num_states = int(self.V.shape[0])
        self.num_actions = int(self.Q.shape[1]) if self.Q.ndim == 2 else 0
        return self


def run_value_iteration(
    output_dir: Union[str, Path] = "results",
    gamma: float = 0.99,
    theta: float = 1e-6,
    max_iterations: int = 10_000,
    max_steps: int = 60,
) -> Dict[str, Any]:
    """Solve the canonical 6x6 Gridworld, evaluate policy rollout, and save outputs."""
    env = GridworldEnv(max_steps=max_steps)
    agent = ValueIterationAgent(
        env=env, gamma=gamma, theta=theta, max_iterations=max_iterations
    )
    solve_result = agent.solve()

    # Evaluate deterministic greedy rollout in the environment
    state, info = env.reset(seed=0)
    total_reward = 0.0
    steps = 0
    collisions = 0
    trajectory: List[Dict[str, Any]] = [
        {"step": 0, "state": state, "pos": list(info["position"]), "mask": info["collected_mask"]}
    ]

    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if info["collision"]:
            collisions += 1
        trajectory.append(
            {
                "step": steps,
                "action": ACTION_NAMES[action],
                "state": next_state,
                "pos": list(info["position"]),
                "mask": info["collected_mask"],
                "reward": reward,
            }
        )
        state = next_state

    out_path = Path(output_dir)
    model_path = agent.save(out_path / "value_iteration_model.npz")
    summary = {
        "gamma": gamma,
        "theta": theta,
        "iterations": solve_result["iterations"],
        "converged": solve_result["converged"],
        "final_delta": solve_result["final_delta"],
        "train_time_sec": solve_result["train_time_sec"],
        "start_value": float(agent.V[0]),
        "eval_rollout": {
            "total_reward": float(total_reward),
            "steps": steps,
            "reached_goal": terminated,
            "truncated": truncated,
            "collectibles_count": info["collectibles_count"],
            "collisions": collisions,
        },
        "V": agent.V.tolist(),
        "Q": agent.Q.tolist(),
        "policy": agent.policy.tolist(),
        "deltas": solve_result["deltas"],
        "trajectory": trajectory,
    }
    summary_path = out_path / "value_iteration_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Value Iteration on the canonical 6x6 Gridworld."
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--theta", type=float, default=1e-6)
    parser.add_argument("--max-iterations", type=int, default=10_000)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    result = run_value_iteration(
        output_dir=args.output_dir,
        gamma=args.gamma,
        theta=args.theta,
        max_iterations=args.max_iterations,
        max_steps=args.max_steps,
    )
    s = result["summary"]
    rollout = s["eval_rollout"]
    print(
        f"Value Iteration converged={s['converged']} in {s['iterations']} iterations "
        f"(final_delta={s['final_delta']:.3e}, time={s['train_time_sec']:.5f}s)"
    )
    print(
        f"V*(start)={s['start_value']:.4f} | Rollout: reward={rollout['total_reward']:.2f}, "
        f"steps={rollout['steps']}, collectibles={rollout['collectibles_count']}, "
        f"goal={rollout['reached_goal']}"
    )
    print(f"Saved model to {result['model_path']} and summary to {result['summary_path']}")


if __name__ == "__main__":
    main()
