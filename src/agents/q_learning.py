"""Tabular Q-Learning implemented from scratch in NumPy...

The agent learns only through ``env.reset()`` and ``env.step()``. It never reads
the explicit transition model ``env.P``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

NUM_STATES: int = 144
NUM_ACTIONS: int = 4


class QLearningAgent:
    """Model-free tabular Q-Learning with epsilon-greedy exploration.

    Args:
        n_states: Number of discrete states (144 for the 6x6 Gridworld).
        n_actions: Number of discrete actions (4).                                                                          
        alpha: Learning rate.
        gamma: Discount factor.
        eps_start: Initial exploration rate.
        eps_min: Lower bound for epsilon.
        eps_decay: Decay parameter applied once per episode.
            * ``decay_type="exponential"``: multiplicative factor
              (``eps <- max(eps_min, eps * eps_decay)``), e.g. ``0.995``.
            * ``decay_type="linear"``: amount subtracted per episode
              (``eps <- max(eps_min, eps - eps_decay)``), e.g. ``0.0005``.
        decay_type: ``"exponential"`` or ``"linear"``.
        seed: Seed for the agent's own RNG (exploration and tie-breaking).
    """

    def __init__(
        self,
        n_states: int = NUM_STATES,
        n_actions: int = NUM_ACTIONS,
        alpha: float = 0.1,
        gamma: float = 0.99,
        eps_start: float = 1.0,
        eps_min: float = 0.05,
        eps_decay: float = 0.995,
        decay_type: str = "exponential",
        seed: Optional[int] = None,
    ) -> None:
        if decay_type not in ("exponential", "linear"):
            raise ValueError(
                f"decay_type must be 'exponential' or 'linear', got {decay_type!r}"
            )
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.eps_start = float(eps_start)
        self.eps_min = float(eps_min)
        self.eps_decay = float(eps_decay)
        self.decay_type = decay_type
        self.epsilon = float(eps_start)
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.history: Dict[str, List[float]] = self._empty_history()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _empty_history() -> Dict[str, List[float]]:
        return {
            "episode_rewards": [],
            "episode_steps": [],
            "episode_success": [],
            "collectibles_collected": [],
            "collisions": [],
            "epsilons": [],
            "train_time_sec": [],
        }

    def _greedy_action(self, state: int) -> int:
        """Argmax with uniform random tie-breaking (no zero-index bias)."""
        q_values = self.Q[state]
        best = np.flatnonzero(q_values == q_values.max())
        if best.size == 1:
            return int(best[0])
        return int(self.rng.choice(best))

    # ------------------------------------------------------------------ policy
    def select_action(self, state: int, explore: bool = True) -> int:
        """Epsilon-greedy action selection.

        With ``explore=False`` the policy is purely greedy: deterministic when a
        strict maximum exists, uniformly random among tied maxima otherwise.
        """
        state = int(state)
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self._greedy_action(state)
    
    def get_policy(self) -> np.ndarray:
        """Greedy policy: best action per state (random tie-break, like Lab 8)."""
        policy = np.zeros(self.n_states, dtype=int)
        for s in range(self.n_states):
            policy[s] = self._greedy_action(s)
        return policy

    def decay_epsilon(self) -> float:
        """Apply one step of epsilon decay and return the new epsilon."""
        if self.decay_type == "exponential":
            self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)
        else:
            self.epsilon = max(self.eps_min, self.epsilon - self.eps_decay)
        return self.epsilon

    # ------------------------------------------------------------------ learning
    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        truncated: bool = False,
    ) -> float:
        """One TD(0) Q-learning update. Returns the TD error.

        * ``terminated=True``  -> target = reward (no bootstrapping).
        * otherwise, including ``truncated=True`` timeouts ->
          target = reward + gamma * max_a' Q[next_state, a'].

        ``truncated`` is accepted for API clarity but deliberately does not
        change the target: a time-limit cut-off is not a real terminal state.
        """
        state, action, next_state = int(state), int(action), int(next_state)
        if terminated:
            target = float(reward)
        else:
            target = float(reward) + self.gamma * float(np.max(self.Q[next_state]))
        td_error = target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error
        return float(td_error)

    def train(
        self,
        env: Any,
        num_episodes: int = 3000,
        max_steps_per_episode: Optional[int] = None,
        seed: Optional[int] = None,
        verbose: bool = False,
        log_every: int = 500,
    ) -> Dict[str, List[float]]:
        """Train for ``num_episodes`` using only ``env.reset()`` / ``env.step()``.

        Each episode ends on ``terminated or truncated``. Epsilon is decayed once
        at the end of every episode. Returns (and stores) the training history.
        """
        self.history = self._empty_history()
        start_time = time.perf_counter()

        for episode in range(num_episodes):
            state, _ = env.reset(seed=seed if (episode == 0 and seed is not None) else None)
            total_reward = 0.0
            steps = 0
            collisions = 0
            collectibles = 0
            terminated = truncated = False

            while not (terminated or truncated):
                action = self.select_action(state, explore=True)
                next_state, reward, terminated, truncated, info = env.step(action)
                self.update(state, action, reward, next_state, terminated, truncated)

                total_reward += reward
                steps += 1
                collisions += int(bool(info.get("collision", False)))
                collectibles = int(info.get("collectibles_count", collectibles))
                state = next_state

                if max_steps_per_episode is not None and steps >= max_steps_per_episode:
                    break

            self.history["episode_rewards"].append(total_reward)
            self.history["episode_steps"].append(steps)
            self.history["episode_success"].append(float(terminated))
            self.history["collectibles_collected"].append(collectibles)
            self.history["collisions"].append(collisions)
            self.history["epsilons"].append(self.epsilon)
            self.history["train_time_sec"].append(time.perf_counter() - start_time)

            self.decay_epsilon()

            if verbose and (episode + 1) % log_every == 0:
                window = slice(-log_every, None)
                print(
                    f"Episode {episode + 1:>6}/{num_episodes} | "
                    f"avg reward {np.mean(self.history['episode_rewards'][window]):7.2f} | "
                    f"success {np.mean(self.history['episode_success'][window]):5.2f} | "
                    f"collectibles {np.mean(self.history['collectibles_collected'][window]):4.2f} | "
                    f"eps {self.epsilon:.3f}"
                )

        return self.history

    # ------------------------------------------------------------------ evaluation
    def evaluate(
        self,
        env: Any,
        num_episodes: int = 20,
        max_steps_per_episode: Optional[int] = None,
    ) -> Dict[str, float]:
        """Run greedy (``explore=False``) episodes and return summary metrics."""
        rewards, steps_list, successes, collected, collisions_list = [], [], [], [], []
        for _ in range(num_episodes):
            state, _ = env.reset()
            total_reward, steps, collisions, collectibles = 0.0, 0, 0, 0
            terminated = truncated = False
            while not (terminated or truncated):
                action = self.select_action(state, explore=False)
                state, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                steps += 1
                collisions += int(bool(info.get("collision", False)))
                collectibles = int(info.get("collectibles_count", collectibles))
                if max_steps_per_episode is not None and steps >= max_steps_per_episode:
                    break
            rewards.append(total_reward)
            steps_list.append(steps)
            successes.append(float(terminated))
            collected.append(collectibles)
            collisions_list.append(collisions)

        return {
            "mean_reward": float(np.mean(rewards)),
            "mean_steps": float(np.mean(steps_list)),
            "success_rate": float(np.mean(successes)),
            "mean_collectibles": float(np.mean(collected)),
            "mean_collisions": float(np.mean(collisions_list)),
        }

    # ------------------------------------------------------------------ persistence
    def save(self, path: Union[str, Path]) -> Path:
        """Save the Q-table. ``.npz`` also stores epsilon; otherwise ``.npy``."""
        path = Path(path)
        if path.suffix not in (".npy", ".npz"):
            path = path.with_suffix(".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".npz":
            np.savez(path, Q=self.Q, epsilon=np.float64(self.epsilon))
        else:
            np.save(path, self.Q)
        return path

    def load(self, path: Union[str, Path]) -> None:
        """Load a Q-table saved by :meth:`save` (exact round-trip)."""
        path = Path(path)
        if path.suffix not in (".npy", ".npz"):
            path = path.with_suffix(".npy")
        if path.suffix == ".npz":
            with np.load(path) as data:
                q = data["Q"]
                if "epsilon" in data:
                    self.epsilon = float(data["epsilon"])
        else:
            q = np.load(path)
        if q.shape != (self.n_states, self.n_actions):
            raise ValueError(
                f"Checkpoint Q shape {q.shape} != {(self.n_states, self.n_actions)}"
            )
        self.Q = q.astype(np.float64, copy=True)


# ---------------------------------------------------------------------- runner
def main(argv: Optional[List[str]] = None) -> None:
    """Standalone entry point: train, checkpoint, and evaluate."""
    from src.env.gridworld import GridworldEnv

    parser = argparse.ArgumentParser(description="Train tabular Q-Learning on Gridworld")
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-min", type=float, default=0.05)
    parser.add_argument("--eps-decay", type=float, default=0.998)
    parser.add_argument("--decay-type", choices=["exponential", "linear"], default="exponential")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/q_table.npy")
    parser.add_argument("--history", type=str, default="checkpoints/q_history.npz")
    args = parser.parse_args(argv)

    env = GridworldEnv()
    agent = QLearningAgent(
        alpha=args.alpha,
        gamma=args.gamma,
        eps_start=args.eps_start,
        eps_min=args.eps_min,
        eps_decay=args.eps_decay,
        decay_type=args.decay_type,
        seed=args.seed,
    )
    history = agent.train(env, num_episodes=args.episodes, seed=args.seed, verbose=True)

    ckpt = agent.save(args.checkpoint)
    hist_path = Path(args.history)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(hist_path, **{k: np.asarray(v) for k, v in history.items()})
    print(f"Saved Q-table to {ckpt} and history to {hist_path}")

    results = agent.evaluate(env, num_episodes=args.eval_episodes)
    print("Greedy evaluation:")
    for key, value in results.items():
        print(f"  {key}: {value:.3f}")


if __name__ == "__main__":
    main()