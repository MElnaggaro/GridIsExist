"""Unit tests for Section 6 Bonus Robustness variants and frozen-policy invariance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.agents import QLearningAgent, REINFORCEAgent, ValueIterationAgent
from src.env import (
    BONUS_CONDITIONS,
    COLLECTIBLES,
    DOWN,
    GOAL_POS,
    NUM_ACTIONS,
    NUM_STATES,
    OBSTACLES,
    START_POS,
    GridworldEnv,
    RewardConfig,
    make_env,
)
from src.eval.evaluate import evaluate_agent

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_official_bonus_conditions_preserve_interface_and_single_factor_isolation() -> None:
    base = make_env("original_baseline")
    assert len(BONUS_CONDITIONS) == 4

    for cond in BONUS_CONDITIONS:
        env = make_env(cond)
        assert env.num_states == NUM_STATES == 144
        assert env.num_actions == NUM_ACTIONS == 4
        assert env.max_steps == 60
        assert env.obstacles == OBSTACLES
        assert env.goal_pos == GOAL_POS
        assert env.collectibles == COLLECTIBLES
        env.verify_transition_model()

    # Variant 1: ONLY start distribution changes (rewards & deterministic dynamics unchanged)
    v1 = make_env("variant_start_dist")
    assert v1.rewards == base.rewards
    assert getattr(v1, "slip_prob", 0.0) == 0.0
    assert v1.P == base.P
    starts = {GridworldEnv.decode_state(v1.reset(seed=i)[0])[:2] for i in range(60)}
    assert len(starts) > 10
    assert GOAL_POS not in starts

    # Variant 2: ONLY transition dynamics change (start (0,0) & rewards unchanged)
    v2 = make_env("variant_transition_slip")
    assert v2.rewards == base.rewards
    assert not getattr(v2, "random_start", False)
    assert getattr(v2, "slip_prob", 0.0) == pytest.approx(0.20)
    assert all(GridworldEnv.decode_state(v2.reset(seed=i)[0])[:2] == START_POS for i in range(15))
    assert any(len(v2.P[0][a]) > 1 for a in range(4))

    # Variant 3: ONLY reward schedule changes (collectible_reward 2.0 -> 0.0; start & dynamics unchanged)
    v3 = make_env("variant_reward_shift")
    assert getattr(v3, "slip_prob", 0.0) == 0.0
    assert not getattr(v3, "random_start", False)
    assert v3.rewards == RewardConfig(
        goal_reward=10.0,
        collectible_reward=0.0,
        step_reward=-0.1,
        collision_reward=-0.5,
    )
    # Walk directly down column 0 from (0,0) to C0 at (5,0): 5 steps -> 4*(-0.1) + 0.0
    v3.reset(seed=0)
    rewards = []
    for _ in range(5):
        _, r, term, trunc, info = v3.step(DOWN)
        rewards.append(r)
        assert not term and not trunc
    assert info["position"] == (5, 0)
    assert info["collectibles_count"] == 1
    assert rewards == pytest.approx([-0.1, -0.1, -0.1, -0.1, 0.0])


def test_frozen_policies_are_strictly_immutable_during_bonus_evaluation() -> None:
    ckpt_dir = RESULTS / "checkpoints"
    vi = ValueIterationAgent().load(ckpt_dir / "value_iteration.npz")
    qa = QLearningAgent()
    qa.load(ckpt_dir / "q_learning_seed42.npz")
    ra = REINFORCEAgent()
    ra.load(ckpt_dir / "reinforce_seed42.pt")

    vi_v_before = vi.V.copy()
    vi_q_before = vi.Q.copy()
    vi_pi_before = vi.policy.copy()
    qa_q_before = qa.Q.copy()
    ra_state_before = {k: v.detach().clone() for k, v in ra.policy.state_dict().items()}

    for cond in BONUS_CONDITIONS:
        for agent in (vi, qa, ra):
            evaluate_agent(agent, make_env(cond), range(20_000, 20_010))

    assert np.array_equal(vi.V, vi_v_before)
    assert np.array_equal(vi.Q, vi_q_before)
    assert np.array_equal(vi.policy, vi_pi_before)
    assert np.array_equal(qa.Q, qa_q_before)
    for k, before_t in ra_state_before.items():
        assert torch.equal(ra.policy.state_dict()[k], before_t)
