"""Unit tests for the deterministic 6x6 Gridworld MDP environment...."""

from collections import deque
from typing import Dict, List, Tuple

import numpy as np
import pytest

from src.env.gridworld import (
    ACTION_DELTAS,
    CANONICAL_MAP,
    COLLECTIBLES,
    DOWN,
    GOAL_POS,
    LEFT,
    NUM_ACTIONS,
    NUM_STATES,
    OBSTACLES,
    RIGHT,
    START_POS,
    UP,
    GridworldEnv,
    RewardConfig,
)


def _bfs_state_paths(env: GridworldEnv) -> Dict[int, List[int]]:
    """Find a shortest action sequence from state 0 to every reachable state_id."""
    start_id = env.encode_state(START_POS[0], START_POS[1], 0)
    paths: Dict[int, List[int]] = {start_id: []}
    queue: deque[int] = deque([start_id])

    while queue:
        sid = queue.popleft()
        if env.is_terminal(sid):
            continue
        for action in range(NUM_ACTIONS):
            _, next_sid, _, _ = env.P[sid][action][0]
            if next_sid not in paths:
                paths[next_sid] = paths[sid] + [action]
                queue.append(next_sid)
    return paths


class TestGridLayoutAndConnectivity:
    def test_canonical_map_matches_constants(self) -> None:
        raw_tokens = (
            "S . . X . C1 "
            ". X . X . . "
            ". X . . . . "
            ". . X X . . "
            ". . . X . X "
            "C0 X . . . G"
        ).split()
        assert len(raw_tokens) == 36
        parsed_obstacles = set()
        for idx, token in enumerate(raw_tokens):
            r, c = divmod(idx, 6)
            assert CANONICAL_MAP[r][c] == token
            if token == "X":
                parsed_obstacles.add((r, c))
            elif token == "S":
                assert (r, c) == START_POS == (0, 0)
            elif token == "G":
                assert (r, c) == GOAL_POS == (5, 5)
            elif token == "C0":
                assert COLLECTIBLES[(r, c)] == 0 and (r, c) == (5, 0)
            elif token == "C1":
                assert COLLECTIBLES[(r, c)] == 1 and (r, c) == (0, 5)

        assert parsed_obstacles == OBSTACLES
        assert len(OBSTACLES) == 9

    def test_map_is_connected_and_goal_reachable(self) -> None:
        env = GridworldEnv()
        assert env.is_connected() is True
        assert env.is_goal_reachable() is True
        # 36 total cells - 9 obstacles = 27 walkable cells
        assert len(env.reachable_cells()) == 27


class TestStateEncodingDecoding:
    def test_all_144_states_round_trip(self) -> None:
        seen_ids = set()
        for row in range(6):
            for col in range(6):
                for mask in range(4):
                    expected_id = (row * 6 + col) * 4 + mask
                    id_from_args = GridworldEnv.encode_state(row, col, mask)
                    id_from_tuple = GridworldEnv.encode_state((row, col, mask))
                    assert id_from_args == expected_id
                    assert id_from_tuple == expected_id
                    assert GridworldEnv.decode_state(expected_id) == (row, col, mask)
                    seen_ids.add(expected_id)

        assert seen_ids == set(range(NUM_STATES))
        assert len(seen_ids) == 144

    @pytest.mark.parametrize(
        "bad_args",
        [
            (-1, 0, 0),
            (6, 0, 0),
            (0, -1, 0),
            (0, 6, 0),
            (0, 0, -1),
            (0, 0, 4),
            (True, 0, 0),
        ],
    )
    def test_encode_state_invalid_inputs(self, bad_args: Tuple[int, int, int]) -> None:
        with pytest.raises(ValueError):
            GridworldEnv.encode_state(*bad_args)

    @pytest.mark.parametrize("bad_id", [-1, 144, 999, True, 1.5])
    def test_decode_state_invalid_inputs(self, bad_id: object) -> None:
        with pytest.raises(ValueError):
            GridworldEnv.decode_state(bad_id)  # type: ignore[arg-type]


class TestActionsAndCollisions:
    def test_reset_initializes_start_state(self) -> None:
        env = GridworldEnv()
        state, info = env.reset(seed=42)
        assert state == 0
        assert env.get_state() == 0
        assert env.decode_state(state) == (0, 0, 0)
        assert env.is_terminal() is False
        assert info["position"] == (0, 0)
        assert info["collected_mask"] == 0
        assert info["step_count"] == 0

    def test_all_four_discrete_actions(self) -> None:
        env = GridworldEnv()
        env.reset()

        # RIGHT -> (0, 1)
        s, r, term, trunc, _ = env.step(RIGHT)
        assert env.decode_state(s) == (0, 1, 0)
        assert r == pytest.approx(-0.1)
        assert not term and not trunc

        # LEFT -> (0, 0)
        s, r, _, _, _ = env.step(LEFT)
        assert env.decode_state(s) == (0, 0, 0)
        assert r == pytest.approx(-0.1)

        # DOWN -> (1, 0)
        s, r, _, _, _ = env.step(DOWN)
        assert env.decode_state(s) == (1, 0, 0)
        assert r == pytest.approx(-0.1)

        # UP -> (0, 0)
        s, r, _, _, _ = env.step(np.int64(UP))
        assert env.decode_state(s) == (0, 0, 0)
        assert r == pytest.approx(-0.1)

    @pytest.mark.parametrize("bad_action", [-1, 4, True, "UP"])
    def test_invalid_action_raises(self, bad_action: object) -> None:
        env = GridworldEnv()
        env.reset()
        with pytest.raises(ValueError):
            env.step(bad_action)  # type: ignore[arg-type]

    def test_boundary_and_obstacle_collisions(self) -> None:
        env = GridworldEnv()
        env.reset()

        # Boundary collisions at (0, 0): LEFT and UP
        for action in (LEFT, UP):
            s, r, term, trunc, info = env.step(action)
            assert env.decode_state(s) == (0, 0, 0)
            assert r == pytest.approx(-0.5)
            assert not term and not trunc
            assert info["collision"] is True

        # Move to (0, 2) and hit obstacle at (0, 3)
        env.step(RIGHT)  # (0, 1)
        s, r, _, _, info = env.step(DOWN)  # hits obstacle (1, 1)
        assert env.decode_state(s) == (0, 1, 0)
        assert r == pytest.approx(-0.5)
        assert info["collision"] is True

        env.step(RIGHT)  # (0, 2)
        s, r, _, _, info = env.step(RIGHT)  # hits obstacle (0, 3)
        assert env.decode_state(s) == (0, 2, 0)
        assert r == pytest.approx(-0.5)
        assert info["collision"] is True


class TestCollectiblesAndTermination:
    def test_collectibles_are_single_use_per_episode(self) -> None:
        env = GridworldEnv()
        env.reset()

        # Walk down col 0 to C0 at (5, 0)
        for _ in range(4):
            s, r, _, _, _ = env.step(DOWN)
            assert r == pytest.approx(-0.1)

        s, r, term, trunc, info = env.step(DOWN)  # lands on C0 (5, 0)
        assert env.decode_state(s) == (5, 0, 0b01)
        assert r == pytest.approx(2.0)
        assert not term and not trunc
        assert info["collected_new"] is True
        assert info["collectibles_count"] == 1

        # Step off and back onto C0 -> normal -0.1, mask unchanged
        env.step(UP)  # (4, 0)
        s, r, _, _, info = env.step(DOWN)  # back on (5, 0)
        assert env.decode_state(s) == (5, 0, 0b01)
        assert r == pytest.approx(-0.1)
        assert info["collected_new"] is False

        # Navigate from (5, 0) to C1 at (0, 5)
        path_to_c1 = [
            UP, RIGHT, RIGHT, DOWN, RIGHT, RIGHT, UP, UP, UP, RIGHT, UP, UP
        ]
        for action in path_to_c1[:-1]:
            env.step(action)
        s, r, term, trunc, info = env.step(path_to_c1[-1])
        assert env.decode_state(s) == (0, 5, 0b11)
        assert r == pytest.approx(2.0)
        assert info["collected_new"] is True
        assert info["collectibles_count"] == 2

        # Re-visit C1 -> normal -0.1
        env.step(DOWN)
        s, r, _, _, info = env.step(UP)
        assert env.decode_state(s) == (0, 5, 0b11)
        assert r == pytest.approx(-0.1)
        assert info["collected_new"] is False

        # Reset restores collectibles
        s, _ = env.reset()
        assert env.decode_state(s) == (0, 0, 0)

    def test_goal_termination_and_absorbing_step(self) -> None:
        env = GridworldEnv()
        env.reset()

        shortest_path = [
            RIGHT, RIGHT, DOWN, DOWN, RIGHT, RIGHT, DOWN, DOWN, DOWN, RIGHT
        ]
        assert len(shortest_path) == 10
        total_reward = 0.0
        for action in shortest_path[:-1]:
            _, r, term, trunc, _ = env.step(action)
            total_reward += r
            assert not term and not trunc

        s, r, term, trunc, info = env.step(shortest_path[-1])
        total_reward += r
        assert env.decode_state(s) == (5, 5, 0)
        assert r == pytest.approx(10.0)
        assert term is True
        assert trunc is False
        assert env.is_terminal() is True
        assert info["reached_goal"] is True
        assert total_reward == pytest.approx(9 * (-0.1) + 10.0)

        # Calling step after termination returns zero reward and stays terminal
        s2, r2, term2, trunc2, info2 = env.step(LEFT)
        assert s2 == s
        assert r2 == pytest.approx(0.0)
        assert term2 is True and trunc2 is False
        assert info2["already_done"] is True

    def test_goal_on_exact_max_step_is_terminated_not_truncated(self) -> None:
        env = GridworldEnv(max_steps=10)
        env.reset()
        shortest_path = [
            RIGHT, RIGHT, DOWN, DOWN, RIGHT, RIGHT, DOWN, DOWN, DOWN, RIGHT
        ]
        for action in shortest_path[:-1]:
            env.step(action)
        _, r, term, trunc, _ = env.step(shortest_path[-1])
        assert r == pytest.approx(10.0)
        assert term is True
        assert trunc is False

    def test_max_steps_truncation(self) -> None:
        env = GridworldEnv(max_steps=60)
        env.reset()
        for step_idx in range(1, 61):
            action = RIGHT if step_idx % 2 == 1 else LEFT
            _, _, term, trunc, _ = env.step(action)
            assert term is False
            if step_idx < 60:
                assert trunc is False
            else:
                assert trunc is True


class TestTransitionModelAndConfiguration:
    def test_transition_model_covers_all_states_and_sums_to_one(self) -> None:
        env = GridworldEnv()
        P = env.build_transition_model()
        assert len(P) == 144
        for s in range(144):
            assert len(P[s]) == 4
            for a in range(4):
                transitions = P[s][a]
                assert len(transitions) == 1
                prob, next_s, _, is_term = transitions[0]
                assert prob == pytest.approx(1.0)
                assert 0 <= next_s < 144
                if env.is_terminal(s):
                    assert next_s == s and is_term is True

    def test_transition_model_matches_step_for_all_reachable_states(self) -> None:
        env = GridworldEnv()
        paths = _bfs_state_paths(env)
        # 24 regular walkable cells * 4 masks (96) + 2 masks on C0 + 2 masks on C1 + 4 goal states = 104
        assert len(paths) == 104

        for state_id, prefix_actions in paths.items():
            for action in range(NUM_ACTIONS):
                env.reset()
                for pre_act in prefix_actions:
                    env.step(pre_act)
                assert env.get_state() == state_id

                next_s, reward, terminated, _, _ = env.step(action)
                prob, p_next_s, p_reward, p_term = env.P[state_id][action][0]
                assert prob == pytest.approx(1.0)
                assert next_s == p_next_s
                assert reward == pytest.approx(p_reward)
                assert terminated is p_term

    def test_configurable_rewards_sync_between_step_and_model(self) -> None:
        cfg = RewardConfig(
            goal_reward=25.0,
            collectible_reward=5.0,
            step_reward=-0.2,
            collision_reward=-1.0,
        )
        env = GridworldEnv(reward_config=cfg)
        s0, _ = env.reset()

        # Collision
        _, r_col, _, _, _ = env.step(LEFT)
        assert r_col == pytest.approx(-1.0)
        assert env.P[s0][LEFT][0][2] == pytest.approx(-1.0)

        # Normal move
        s1, r_move, _, _, _ = env.step(DOWN)
        assert r_move == pytest.approx(-0.2)
        assert env.P[s0][DOWN][0][2] == pytest.approx(-0.2)

        # Collectible C0
        for _ in range(3):
            s1, _, _, _, _ = env.step(DOWN)
        _, r_c0, _, _, _ = env.step(DOWN)
        assert r_c0 == pytest.approx(5.0)
        assert env.P[s1][DOWN][0][2] == pytest.approx(5.0)


class TestRendererAndFullEpisode:
    def test_render_ansi_and_human(self, capsys: pytest.CaptureFixture[str]) -> None:
        env = GridworldEnv()
        env.reset()
        ansi_start = env.render(mode="ansi")
        assert "A" in ansi_start
        assert "C0" in ansi_start
        assert "C1" in ansi_start
        assert "G" in ansi_start
        assert "Mask: 00" in ansi_start

        # Collect C0 and verify C0 disappears from grid render
        for _ in range(5):
            env.step(DOWN)
        env.step(UP)
        ansi_after = env.render()
        assert "C0" not in ansi_after.splitlines()[:-1]
        assert "Mask: 01" in ansi_after

        env.render(mode="human")
        captured = capsys.readouterr()
        assert "Mask: 01" in captured.out

        with pytest.raises(ValueError):
            env.render(mode="rgb_array")

    def test_full_optimal_episode_with_both_collectibles(self) -> None:
        env = GridworldEnv(max_steps=60)
        env.reset(seed=7)

        # S(0,0) -> C0(5,0) -> C1(0,5) -> G(5,5) in 24 steps
        optimal_actions = [
            DOWN, DOWN, DOWN, DOWN, DOWN,  # to C0 (5,0) [5 steps]
            UP, RIGHT, RIGHT, DOWN, RIGHT, RIGHT, UP, UP, UP, RIGHT, UP, UP,  # to C1 (0,5) [12 steps]
            DOWN, DOWN, LEFT, DOWN, DOWN, DOWN, RIGHT,  # to G (5,5) [7 steps]
        ]
        assert len(optimal_actions) == 24

        total_reward = 0.0
        terminated = False
        truncated = False
        for action in optimal_actions:
            _, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

        assert terminated is True
        assert truncated is False
        assert env.decode_state(env.get_state()) == (5, 5, 0b11)
        # 21 normal moves (-0.1) + 2 collectibles (+2.0 each) + 1 goal (+10.0)
        assert total_reward == pytest.approx(21 * (-0.1) + 4.0 + 10.0)
