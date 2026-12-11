"""Unified held-out evaluation for Value Iteration, Q-Learning and REINFORCE..."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Sequence

import numpy as np

from src.eval.metrics import summarize_episodes

PolicyFn = Callable[[int], int]

# Held-out evaluation seeds (never used for training / hyper-parameter selection).
DEFAULT_EVAL_SEEDS: Sequence[int] = tuple(range(10_000, 10_100))


def make_policy_fn(agent: Any) -> PolicyFn:
    """Return a ``state_id -> action`` function that is greedy/deterministic.
         ..
    * Value Iteration: the extracted optimal policy.
    * Q-Learning: ``argmax_a Q[s, a]`` with a fixed tie-break (lowest index),
      NOT the agent's random tie-break, so evaluation is reproducible.
    * REINFORCE: ``argmax`` of the policy logits.
    * Any plain callable / array-like policy table is also accepted.
    """
    from src.agents.q_learning import QLearningAgent
    from src.agents.reinforce import REINFORCEAgent
    from src.agents.value_iteration import ValueIterationAgent

    if isinstance(agent, ValueIterationAgent):
        return lambda s: agent.select_action(int(s))
    if isinstance(agent, QLearningAgent):
        q_table = agent.Q.copy()
        return lambda s: int(np.argmax(q_table[int(s)]))
    if isinstance(agent, REINFORCEAgent):
        agent.policy.eval()
        return lambda s: agent.select_action(int(s), deterministic=True)
    if callable(agent):
        return lambda s: int(agent(int(s)))
    table = np.asarray(agent)
    if table.ndim == 1:
        return lambda s: int(table[int(s)])
    raise TypeError(f"Unsupported agent type: {type(agent).__name__}")


def evaluate_policy(
    policy_fn: PolicyFn,
    env: Any,
    eval_seeds: Iterable[int] = DEFAULT_EVAL_SEEDS,
) -> Dict[str, Any]:
    """Run one greedy episode per evaluation seed and compute all metrics.

    NOTE: the canonical Gridworld is deterministic with a fixed map, so with a
    deterministic policy every episode follows the same trajectory. The summary
    reports ``n_unique_trajectories`` so this is visible; do not present the
    evaluation episodes as independent samples.
    """
    episodes: List[Dict[str, Any]] = []
    for seed in eval_seeds:
        state, _ = env.reset(seed=int(seed))
        total, steps, collisions, collectibles = 0.0, 0, 0, 0
        terminated = truncated = False
        states = [int(state)]
        while not (terminated or truncated):
            action = int(policy_fn(state))
            state, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            steps += 1
            collisions += int(bool(info.get("collision", False)))
            collectibles = int(info.get("collectibles_count", collectibles))
            states.append(int(state))
        episodes.append(
            {
                "seed": int(seed),
                "total_reward": total,
                "length": steps,
                "success": float(terminated),  # reached goal (not time-out)
                "collectibles": collectibles,
                "collisions": collisions,
                "trajectory": tuple(states),
            }
        )
    return {"summary": summarize_episodes(episodes), "episodes": episodes}


def evaluate_agent(
    agent: Any, env: Any, eval_seeds: Iterable[int] = DEFAULT_EVAL_SEEDS
) -> Dict[str, Any]:
    """Convenience wrapper: build the greedy policy function, then evaluate it."""
    return evaluate_policy(make_policy_fn(agent), env, eval_seeds)