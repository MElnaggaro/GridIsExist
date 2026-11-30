"""Unit tests for the from-scratch NumPy Value Iteration agent."""

from pathlib import Path

import numpy as np
import pytest

from src.agents.value_iteration import ValueIterationAgent, run_value_iteration
from src.env.gridworld import GridworldEnv


def _make_toy_mdp():
    """Build a 3-state deterministic chain MDP: 0 <-> 1 -> 2 (terminal).

    Actions: 0 (LEFT/STAY), 1 (RIGHT).
    From state 0: action 0 stays at 0 (-1.0), action 1 moves to 1 (-0.1).
    From state 1: action 0 moves to 0 (-0.1), action 1 moves to 2 (+10.0, terminal).
    From state 2 (terminal): self-loop with 0.0 reward and is_terminal=True.
    """
    return {
        0: {
            0: [(1.0, 0, -1.0, False)],
            1: [(1.0, 1, -0.1, False)],
        },
        1: {
            0: [(1.0, 0, -0.1, False)],
            1: [(1.0, 2, 10.0, True)],
        },
        2: {
            0: [(1.0, 2, 0.0, True)],
            1: [(1.0, 2, 0.0, True)],
        },
    }


class TestValueIterationCore:
    def test_exact_convergence_on_hand_computed_toy_mdp(self) -> None:
        P = _make_toy_mdp()
        gamma = 0.9
        agent = ValueIterationAgent(P=P, gamma=gamma, theta=1e-9, max_iterations=100)
        result = agent.solve()

        assert result["converged"] is True
        assert result["final_delta"] < 1e-9
        assert len(result["deltas"]) == result["iterations"]

        # Exact analytical values:
        # V*(2) = 0.0 (terminal)
        # V*(1) = 10.0 (terminal transition, no bootstrapping)
        # V*(0) = -0.1 + 0.9 * 10.0 = 8.9
        expected_V = np.array([8.9, 10.0, 0.0])
        np.testing.assert_allclose(agent.V, expected_V, atol=1e-8)
        assert agent.select_action(0) == 1
        assert agent.select_action(1) == 1

    def test_stochastic_transitions_and_no_terminal_bootstrapping(self) -> None:
        # State 0 -> action 0 goes to state 1 (prob 0.5, r=2, non-terminal)
        # or state 2 (prob 0.5, r=10, terminal).
        # State 1 -> self-loop (r=1.0, non-terminal) -> V*(1) = 1 / (1 - 0.5) = 2.0
        # State 2 -> if non-terminal action exists with nonzero reward, V*(2) != 0,
        # yet transition (0, 0) -> 2 has is_terminal=True so it MUST NOT bootstrap V*(2).
        P = {
            0: {
                0: [(0.5, 1, 2.0, False), (0.5, 2, 10.0, True)],
            },
            1: {
                0: [(1.0, 1, 1.0, False)],
            },
            2: {
                0: [(1.0, 2, 100.0, True)],
            },
        }
        gamma = 0.5
        agent = ValueIterationAgent(P=P, gamma=gamma, theta=1e-10, max_iterations=500)
        agent.solve()

        # V*(1) = 2.0; V*(2) = 100.0 (because transition from 2->2 has r=100, is_terminal=True)
        # V*(0) = 0.5 * (2.0 + 0.5 * 2.0) + 0.5 * (10.0 + 0.0) = 1.5 + 5.0 = 6.5
        assert agent.V[1] == pytest.approx(2.0, abs=1e-8)
        assert agent.V[2] == pytest.approx(100.0, abs=1e-8)
        assert agent.V[0] == pytest.approx(6.5, abs=1e-8)

    def test_max_iterations_stopping_condition(self) -> None:
        env = GridworldEnv()
        agent = ValueIterationAgent(env=env, gamma=0.99, theta=1e-12, max_iterations=3)
        result = agent.solve()

        assert result["converged"] is False
        assert result["iterations"] == 3
        assert len(result["deltas"]) == 3

    def test_invalid_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            ValueIterationAgent(gamma=1.5)
        with pytest.raises(ValueError):
            ValueIterationAgent(theta=0.0)
        with pytest.raises(ValueError):
            ValueIterationAgent(max_iterations=0)

        agent = ValueIterationAgent()
        with pytest.raises(RuntimeError):
            agent.solve()
        with pytest.raises(RuntimeError):
            agent.select_action(0)


class TestValueIterationOnGridworld:
    def test_converges_and_solves_canonical_6x6_gridworld(self) -> None:
        env = GridworldEnv(max_steps=60)
        agent = ValueIterationAgent(env=env, gamma=0.99, theta=1e-6)
        result = agent.solve()

        assert result["converged"] is True
        assert result["final_delta"] < 1e-6
        assert result["train_time_sec"] >= 0.0
        assert agent.V.shape == (144,)
        assert agent.Q.shape == (144, 4)
        assert agent.policy.shape == (144,)

        # Terminal goal states (5, 5, mask) must stay 0.0
        for mask in range(4):
            goal_id = env.encode_state(5, 5, mask)
            assert agent.V[goal_id] == pytest.approx(0.0)

        # Extracted policy must select an action achieving max Q(s, a) for every state
        for s in range(144):
            chosen = agent.select_action(s)
            assert agent.Q[s, chosen] == pytest.approx(np.max(agent.Q[s]))

        # Tuple state input also works
        assert agent.select_action((0, 0, 0)) == agent.select_action(0)

        # Rollout in the environment reaches the goal cleanly without truncation
        state, _ = env.reset(seed=42)
        discounted_return = 0.0
        discount = 1.0
        terminated = False
        truncated = False
        steps = 0

        while not (terminated or truncated):
            action = agent.select_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            discounted_return += discount * reward
            discount *= agent.gamma
            steps += 1
            assert info["collision"] is False

        assert terminated is True
        assert truncated is False
        assert steps <= 60
        assert discounted_return == pytest.approx(agent.V[0], abs=1e-6)

    def test_save_and_load_preserve_state_and_policy(self, tmp_path: Path) -> None:
        env = GridworldEnv()
        agent = ValueIterationAgent(env=env, gamma=0.99, theta=1e-6)
        agent.solve()

        ckpt_path = tmp_path / "vi_checkpoint.npz"
        saved_path = agent.save(ckpt_path)
        assert saved_path == ckpt_path
        assert ckpt_path.exists()

        loaded = ValueIterationAgent().load(ckpt_path)
        np.testing.assert_allclose(loaded.V, agent.V)
        np.testing.assert_allclose(loaded.Q, agent.Q)
        np.testing.assert_array_equal(loaded.policy, agent.policy)
        assert loaded.deltas == pytest.approx(agent.deltas)
        assert loaded.iterations == agent.iterations
        assert loaded.gamma == pytest.approx(agent.gamma)
        assert loaded.theta == pytest.approx(agent.theta)
        assert loaded.converged == agent.converged

        for s in range(144):
            assert loaded.select_action(s) == agent.select_action(s)

    def test_run_value_iteration_cli_helper_writes_outputs(self, tmp_path: Path) -> None:
        output = run_value_iteration(output_dir=tmp_path)
        assert Path(output["model_path"]).exists()
        assert Path(output["summary_path"]).exists()
        assert output["summary"]["converged"] is True
        assert output["summary"]["eval_rollout"]["reached_goal"] is True
