"""Reinforcement learning agents package."""

from typing import Any


def __getattr__(name: str) -> Any:
    if name == "ValueIterationAgent":
        from src.agents.value_iteration import ValueIterationAgent

        return ValueIterationAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["ValueIterationAgent"]
