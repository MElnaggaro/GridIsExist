"""REINFORCE (Monte Carlo policy gradient) implemented from scratch in PyTorch..."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from src.env.gridworld import GRID_COLS, GRID_ROWS, NUM_ACTIONS, GridworldEnv

FEATURE_DIM: int = GRID_ROWS + GRID_COLS + 2  # 6 + 6 + 2 = 14


def encode_features(state_id: int) -> torch.Tensor:
    """Encode a state id as a 14-dim float tensor.

    Layout: ``[0:6]`` one-hot row, ``[6:12]`` one-hot column,
    ``[12]`` collectible bit 0 (C0), ``[13]`` collectible bit 1 (C1).
    """
    row, col, mask = GridworldEnv.decode_state(state_id)
    features = torch.zeros(FEATURE_DIM, dtype=torch.float32)
    features[row] = 1.0
    features[GRID_ROWS + col] = 1.0
    features[GRID_ROWS + GRID_COLS] = float(mask & 1)
    features[GRID_ROWS + GRID_COLS + 1] = float((mask >> 1) & 1)
    return features


def encode_state(state_id: int) -> torch.Tensor:
    """Issue #5 public name for the 14-dim state encoding (see :func:`encode_features`)."""
    return encode_features(state_id)


class PolicyNetwork(nn.Module):
    """MLP policy: 14 -> 64 -> 64 -> 4 (action logits)."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = 64,
        n_actions: int = NUM_ACTIONS,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class REINFORCEAgent:
    """REINFORCE with per-episode return standardization and gradient clipping."""

    def __init__(
        self,
        lr: float = 1e-3,
        gamma: float = 0.99,
        hidden_dim: int = 64,
        max_grad_norm: float = 1.0,
        seed: Optional[int] = None,
        device: Union[str, torch.device] = "cpu",
        center_returns: bool = False,
    ) -> None:
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        self.lr = float(lr)
        self.gamma = float(gamma)
        self.hidden_dim = int(hidden_dim)
        self.max_grad_norm = float(max_grad_norm)
        self.center_returns = bool(center_returns)
        self.device = torch.device(device)
        self.policy = PolicyNetwork(FEATURE_DIM, hidden_dim, NUM_ACTIONS).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.lr)
        self.history: Dict[str, List[float]] = self._empty_history()

    @staticmethod
    def _empty_history() -> Dict[str, List[float]]:
        return {
            "episode_rewards": [],
            "episode_steps": [],
            "episode_success": [],
            "collectibles_collected": [],
            "collisions": [],
            "losses": [],
            "train_time_sec": [],
        }

    # ------------------------------------------------------------------ policy
    def _logits(self, state: int) -> torch.Tensor:
        return self.policy(encode_features(int(state)).to(self.device))

    def _sample(self, state: int) -> Tuple[int, torch.Tensor]:
        """Sample an action and return it with its log-probability (graph kept)."""
        dist = Categorical(logits=self._logits(state))
        action = dist.sample()
        return int(action.item()), dist.log_prob(action)

    def select_action(self, state: int, deterministic: bool = False) -> int:
        """Stochastic sampling for training, ``argmax(logits)`` for evaluation."""
        if deterministic:
            with torch.no_grad():
                return int(torch.argmax(self._logits(state)).item())
        with torch.no_grad():
            dist = Categorical(logits=self._logits(state))
            return int(dist.sample().item())

    # ------------------------------------------------------------------ returns
    @staticmethod
    def compute_returns(rewards: Sequence[float], gamma: float) -> torch.Tensor:
        """Discounted returns ``G_t = sum_{k>=t} gamma^(k-t) r_k`` (not normalized)."""
        returns = torch.zeros(len(rewards), dtype=torch.float32)
        running = 0.0
        for t in reversed(range(len(rewards))):
            running = float(rewards[t]) + gamma * running
            returns[t] = running
        return returns

    @staticmethod
    def normalize_returns(
        returns: torch.Tensor, eps: float = 1e-8, center: bool = False
    ) -> torch.Tensor:
        """Scale returns by their standard deviation, safely.

        By default the returns are only *scaled* (``G / std``), not mean-centered.
        Per-episode mean-centering was found to be harmful here: in a successful
        episode every return is positive, and subtracting the episode mean turns
        the early (correct) actions into negative-advantage samples. The stochastic
        policy still trains, but the greedy (argmax) policy often ends in a loop
        (about half the seeds failed deterministic evaluation). Pass
        ``center=True`` for classic standardization.

        * length <= 1: returned unchanged (std undefined).
        * zero (near-zero) std: no division (returns are centered if requested,
          otherwise unchanged), so no blow-up / NaN.
        """
        if returns.numel() <= 1:
            return returns
        mean = returns.mean()
        std = returns.std(unbiased=False)
        if not torch.isfinite(std) or std.item() < eps:
            return returns - mean if center else returns
        if center:
            return (returns - mean) / (std + eps)
        return returns / (std + eps)

    # ------------------------------------------------------------------ learning
    def update_policy(
        self, log_probs: Sequence[torch.Tensor], returns: torch.Tensor
    ) -> float:
        """One REINFORCE gradient step: ``L = -sum_t log pi(a_t|s_t) * G~_t``."""
        returns = returns.to(self.device)
        loss = -(torch.stack(list(log_probs)) * returns).sum()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=self.max_grad_norm)
        self.optimizer.step()
        return float(loss.item())

    def train(
        self,
        env: Any,
        num_episodes: int = 3000,
        seed: Optional[int] = None,
        verbose: bool = False,
        log_every: int = 250,
    ) -> Dict[str, List[float]]:
        """Train with stochastic sampling. Episodes end on terminated or truncated."""
        self.history = self._empty_history()
        self.policy.train()
        start_time = time.perf_counter()

        for episode in range(num_episodes):
            state, _ = env.reset(seed=seed if (episode == 0 and seed is not None) else None)
            log_probs: List[torch.Tensor] = []
            rewards: List[float] = []
            collisions = 0
            collectibles = 0
            terminated = truncated = False

            while not (terminated or truncated):
                action, log_prob = self._sample(state)
                state, reward, terminated, truncated, info = env.step(action)
                log_probs.append(log_prob)
                rewards.append(float(reward))
                collisions += int(bool(info.get("collision", False)))
                collectibles = int(info.get("collectibles_count", collectibles))

            returns = self.normalize_returns(
                self.compute_returns(rewards, self.gamma), center=self.center_returns
            )
            loss = self.update_policy(log_probs, returns)

            self.history["episode_rewards"].append(float(sum(rewards)))
            self.history["episode_steps"].append(len(rewards))
            self.history["episode_success"].append(float(terminated))
            self.history["collectibles_collected"].append(collectibles)
            self.history["collisions"].append(collisions)
            self.history["losses"].append(loss)
            self.history["train_time_sec"].append(time.perf_counter() - start_time)

            if verbose and (episode + 1) % log_every == 0:
                window = slice(-log_every, None)
                print(
                    f"Episode {episode + 1:>6}/{num_episodes} | "
                    f"avg reward {np.mean(self.history['episode_rewards'][window]):7.2f} | "
                    f"success {np.mean(self.history['episode_success'][window]):5.2f} | "
                    f"collectibles {np.mean(self.history['collectibles_collected'][window]):4.2f}"
                )

        return self.history

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, env: Any, num_episodes: int = 20) -> Dict[str, float]:
        """Deterministic (``argmax``) evaluation."""
        self.policy.eval()
        rewards, steps_list, successes, collected, collisions_list = [], [], [], [], []
        for _ in range(num_episodes):
            state, _ = env.reset()
            total, steps, collisions, collectibles = 0.0, 0, 0, 0
            terminated = truncated = False
            while not (terminated or truncated):
                action = self.select_action(state, deterministic=True)
                state, reward, terminated, truncated, info = env.step(action)
                total += reward
                steps += 1
                collisions += int(bool(info.get("collision", False)))
                collectibles = int(info.get("collectibles_count", collectibles))
            rewards.append(total)
            steps_list.append(steps)
            successes.append(float(terminated))
            collected.append(collectibles)
            collisions_list.append(collisions)
        self.policy.train()
        return {
            "mean_reward": float(np.mean(rewards)),
            "mean_steps": float(np.mean(steps_list)),
            "success_rate": float(np.mean(successes)),
            "mean_collectibles": float(np.mean(collected)),
            "mean_collisions": float(np.mean(collisions_list)),
        }

    # ------------------------------------------------------------------ persistence
    def save(self, path: Union[str, Path]) -> Path:
        """Save a ``.pt`` checkpoint (weights + hyperparameters)."""
        path = Path(path)
        if path.suffix != ".pt":
            path = path.with_suffix(".pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.policy.state_dict(),
                "lr": self.lr,
                "gamma": self.gamma,
                "hidden_dim": self.hidden_dim,
            },
            path,
        )
        return path

    def load(self, path: Union[str, Path]) -> None:
        """Load weights saved by :meth:`save`."""
        path = Path(path)
        if path.suffix != ".pt":
            path = path.with_suffix(".pt")
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(checkpoint["state_dict"])


# ---------------------------------------------------------------------- runner
def main(argv: Optional[List[str]] = None) -> None:
    """Standalone entry point: train, checkpoint, and evaluate."""
    parser = argparse.ArgumentParser(description="Train REINFORCE on Gridworld")
    parser.add_argument("--episodes", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/reinforce.pt")
    parser.add_argument("--history", type=str, default="checkpoints/reinforce_history.npz")
    args = parser.parse_args(argv)

    env = GridworldEnv()
    agent = REINFORCEAgent(lr=args.lr, gamma=args.gamma, seed=args.seed)
    history = agent.train(env, num_episodes=args.episodes, seed=args.seed, verbose=True)

    ckpt = agent.save(args.checkpoint)
    hist_path = Path(args.history)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(hist_path, **{k: np.asarray(v) for k, v in history.items()})
    print(f"Saved model to {ckpt} and history to {hist_path}")

    results = agent.evaluate(env, num_episodes=args.eval_episodes)
    print("Deterministic evaluation:")
    for key, value in results.items():
        print(f"  {key}: {value:.3f}")


if __name__ == "__main__":
    main()