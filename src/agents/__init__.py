"""Reinforcement learning agents package (lazy exports keep torch optional)."""

from typing import Any


def __getattr__(name: str) -> Any:
    if name == "ValueIterationAgent":
        from src.agents.value_iteration import ValueIterationAgent

        return ValueIterationAgent
    if name == "QLearningAgent":
        from src.agents.q_learning import QLearningAgent

        return QLearningAgent
    if name == "REINFORCEAgent":
        from src.agents.reinforce import REINFORCEAgent

        return REINFORCEAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["ValueIterationAgent", "QLearningAgent", "REINFORCEAgent"]
