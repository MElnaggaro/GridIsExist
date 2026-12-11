"""Unit tests for the tabular Q-Learning agent...."""

from pathlib import Path

import numpy as np
import pytest

from src.agents.q_learning import QLearningAgent
from src.env.gridworld import DOWN, GridworldEnv


class _NoPEnv(GridworldEnv):
    """Gridworld whose transition model raises if anything reads ``env.P``."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    @property
    def P(self):  # type: ignore[override]
        raise AssertionError("Agent must not access env.P")

    @P.setter
    def P(self, value) -> None:
        self.__dict__["_real_P"] = value


def test_q_table_shape_and_no_env_p_access() -> None:
    agent = QLearningAgent(seed=0)
    assert agent.Q.shape == (144, 4)
    assert np.all(agent.Q == 0)

    env = _NoPEnv()
    with pytest.raises(AssertionError):
        _ = env.P  # sanity check: the guard works
    agent.train(env, num_episodes=5, seed=0)  # would raise if P were read
    agent.evaluate(env, num_episodes=2)
    assert agent.Q.shape == (144, 4)


def test_update_terminated_uses_no_bootstrap() -> None:
    agent = QLearningAgent(alpha=0.1, gamma=0.99)
    agent.Q[5, 2] = 1.0
    agent.Q[9] = [100.0, 100.0, 100.0, 100.0]  # must be ignored
    agent.update(5, 2, reward=10.0, next_state=9, terminated=True, truncated=False)
    # target = 10; Q = 1 + 0.1 * (10 - 1) = 1.9
    assert agent.Q[5, 2] == pytest.approx(1.9)


def test_update_truncated_still_bootstraps() -> None:
    agent = QLearningAgent(alpha=0.1, gamma=0.99)
    agent.Q[5, 2] = 1.0
    agent.Q[9] = [1.0, 2.0, 3.0, 0.5]
    agent.update(5, 2, reward=-0.1, next_state=9, terminated=False, truncated=True)
    target = -0.1 + 0.99 * 3.0  # 2.87
    assert agent.Q[5, 2] == pytest.approx(1.0 + 0.1 * (target - 1.0))


def test_update_non_terminal_exact_value() -> None:
    agent = QLearningAgent(alpha=0.1, gamma=0.99)
    agent.Q[9] = [1.0, 2.0, 3.0, 0.5]
    agent.update(5, 2, reward=-0.1, next_state=9, terminated=False)
    assert agent.Q[5, 2] == pytest.approx(0.1 * (-0.1 + 0.99 * 3.0))


def test_random_tie_breaking_when_equal() -> None:
    agent = QLearningAgent(seed=123)
    state = 7
    actions = {agent.select_action(state, explore=False) for _ in range(200)}
    assert actions == {0, 1, 2, 3}  # not stuck on index 0

    agent.Q[state] = [1.0, 5.0, 5.0, 1.0]
    actions = {agent.select_action(state, explore=False) for _ in range(200)}
    assert actions == {1, 2}


def test_greedy_is_deterministic_with_strict_max() -> None:
    agent = QLearningAgent(seed=1)
    agent.Q[3] = [0.1, 0.2, 0.9, 0.3]
    assert {agent.select_action(3, explore=False) for _ in range(100)} == {2}


def test_epsilon_decay_modes_and_floor() -> None:
    exp = QLearningAgent(eps_start=1.0, eps_min=0.05, eps_decay=0.5)
    for _ in range(20):
        exp.decay_epsilon()
    assert exp.epsilon == pytest.approx(0.05)

    lin = QLearningAgent(eps_start=1.0, eps_min=0.05, eps_decay=0.1, decay_type="linear")
    lin.decay_epsilon()
    assert lin.epsilon == pytest.approx(0.9)
    for _ in range(50):
        lin.decay_epsilon()
    assert lin.epsilon == pytest.approx(0.05)


@pytest.mark.parametrize("suffix", [".npy", ".npz"])
def test_save_load_preserves_q_exactly(tmp_path: Path, suffix: str) -> None:
    agent = QLearningAgent(seed=0)
    agent.Q = np.random.default_rng(0).normal(size=(144, 4))
    path = agent.save(tmp_path / f"q{suffix}")

    other = QLearningAgent(seed=1)
    other.load(path)
    assert np.array_equal(agent.Q, other.Q)


def test_training_history_and_learning() -> None:
    env = GridworldEnv()
    agent = QLearningAgent(eps_decay=0.995, seed=0)
    history = agent.train(env, num_episodes=1500, seed=0)

    for key in (
        "episode_rewards", "episode_steps", "episode_success",
        "collectibles_collected", "collisions", "epsilons", "train_time_sec",
    ):
        assert len(history[key]) == 1500

    results = agent.evaluate(env, num_episodes=5)
    assert results["success_rate"] == 1.0
    assert results["mean_reward"] > 0.0

# to test the greedy action selection, we can check that the policy returned by get_policy() matches the argmax of the Q-table for each state
def test_get_policy_matches_argmax() -> None:
    agent = QLearningAgent(seed=0)
    agent.Q[:] = 0
    agent.Q[3] = [0.1, 0.2, 0.9, 0.3]
    policy = agent.get_policy()
    assert policy.shape == (144,)
    assert policy[3] == 2
    assert set(policy.tolist()) <= {0, 1, 2, 3}