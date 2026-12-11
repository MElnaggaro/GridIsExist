"""Unit tests for the REINFORCE agent...."""

from pathlib import Path

import pytest
import torch
from torch.distributions import Categorical
from src.agents.reinforce import (
    FEATURE_DIM,
    PolicyNetwork,
    REINFORCEAgent,
    encode_features,
    encode_state,
)
from src.env.gridworld import GridworldEnv

def test_encode_features_shape_and_active_indices() -> None:
    cases = [
        ((0, 0, 0), [0, 6]),
        ((2, 4, 0b01), [2, 10, 12]),
        ((5, 5, 0b10), [5, 11, 13]),
        ((3, 1, 0b11), [3, 7, 12, 13]),
    ]
    for (row, col, mask), expected in cases:
        feats = encode_features(GridworldEnv.encode_state(row, col, mask))
        assert feats.shape == (14,)
        assert feats.shape == (FEATURE_DIM,)
        assert torch.nonzero(feats).flatten().tolist() == expected
        assert set(feats.tolist()) <= {0.0, 1.0}


def test_policy_network_outputs_four_logits() -> None:
    net = PolicyNetwork()
    logits = net(encode_features(0))
    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()


def test_compute_returns_matches_hand_calculation() -> None:
    returns = REINFORCEAgent.compute_returns([1.0, 2.0, 3.0], gamma=0.5)
    # G2 = 3; G1 = 2 + 0.5*3 = 3.5; G0 = 1 + 0.5*3.5 = 2.75
    assert returns.tolist() == pytest.approx([2.75, 3.5, 3.0])

    single = REINFORCEAgent.compute_returns([-0.5], gamma=0.99)
    assert single.tolist() == pytest.approx([-0.5])


def test_normalize_returns_edge_cases_have_no_nan() -> None:
    one = REINFORCEAgent.normalize_returns(torch.tensor([4.0]))
    assert torch.equal(one, torch.tensor([4.0]))

    # zero std: never divides, never NaN (with and without centering)
    flat = REINFORCEAgent.normalize_returns(torch.tensor([2.0, 2.0, 2.0]))
    assert torch.isfinite(flat).all()
    assert torch.allclose(flat, torch.tensor([2.0, 2.0, 2.0]))
    flat_c = REINFORCEAgent.normalize_returns(torch.tensor([2.0, 2.0, 2.0]), center=True)
    assert torch.allclose(flat_c, torch.zeros(3))

    # default: scale by std only (sign and ordering of the returns are preserved)
    scaled = REINFORCEAgent.normalize_returns(torch.tensor([1.0, 2.0, 3.0]))
    assert scaled.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-4)
    assert (scaled > 0).all()

    # center=True: classic standardization
    normal = REINFORCEAgent.normalize_returns(torch.tensor([1.0, 2.0, 3.0]), center=True)
    assert normal.mean().abs().item() < 1e-6
    assert normal.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-4)


def test_one_update_gives_finite_nonzero_gradients() -> None:
    torch.manual_seed(0)
    agent = REINFORCEAgent(lr=1e-3, seed=0)
    log_probs, rewards = [], [-0.1, -0.1, 10.0]
    for state in (0, 4, 8):
        _, lp = agent._sample(state)
        log_probs.append(lp)
    returns = agent.normalize_returns(agent.compute_returns(rewards, 0.99))
    loss = agent.update_policy(log_probs, returns)

    assert loss == loss  # not NaN
    grads = [p.grad for p in agent.policy.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads)
    total_norm = torch.sqrt(sum((g ** 2).sum() for g in grads)).item()
    assert total_norm <= 1.0 + 1e-4  # clipped (grads are stored post-clip)


def test_save_load_preserves_logits(tmp_path: Path) -> None:
    agent = REINFORCEAgent(seed=0)
    path = agent.save(tmp_path / "policy.pt")
    other = REINFORCEAgent(seed=99)
    other.load(path)

    x = encode_features(GridworldEnv.encode_state(2, 3, 1))
    with torch.no_grad():
        assert torch.equal(agent.policy(x), other.policy(x))


def test_deterministic_selection_is_argmax() -> None:
    agent = REINFORCEAgent(seed=0)
    for state in (0, 17, 100):
        expected = int(torch.argmax(agent._logits(state)).item())
        assert {agent.select_action(state, deterministic=True) for _ in range(10)} == {expected}


def test_short_training_run_is_finite() -> None:
    env = GridworldEnv()
    agent = REINFORCEAgent(seed=0)
    history = agent.train(env, num_episodes=20, seed=0)
    assert len(history["episode_rewards"]) == 20
    assert all(l == l for l in history["losses"])  # no NaN
    results = agent.evaluate(env, num_episodes=2)
    assert set(results) >= {"success_rate", "mean_reward"}
    
def test_encode_state_alias() -> None:
    sid = GridworldEnv.encode_state(2, 4, 1)
    assert torch.equal(encode_state(sid), encode_features(sid))


def test_policy_outputs_valid_probability_distribution() -> None:
    net = PolicyNetwork()
    for state in range(144):
        probs = Categorical(logits=net(encode_features(state))).probs
        assert probs.shape == (4,)
        assert (probs >= 0).all() and (probs <= 1).all()
        assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)


def test_update_changes_parameters() -> None:
    agent = REINFORCEAgent(lr=1e-2, seed=0)
    before = [p.detach().clone() for p in agent.policy.parameters()]
    log_probs = [agent._sample(s)[1] for s in (0, 4, 8)]
    returns = agent.normalize_returns(agent.compute_returns([-0.1, -0.1, 10.0], 0.99))
    agent.update_policy(log_probs, returns)
    after = list(agent.policy.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after))

def test_loss_matches_policy_gradient_objective() -> None:
    """update_policy must minimise L = -sum_t log pi(a_t|s_t) * G_t (hand-computed)."""
    agent = REINFORCEAgent(lr=1e-3, seed=0)
    states = [0, 4, 8]
    log_probs = [agent._sample(s)[1] for s in states]
    returns = REINFORCEAgent.compute_returns([-0.1, -0.1, 10.0], 0.99)
    expected = -sum(float(lp) * float(g) for lp, g in zip(log_probs, returns))
    assert agent.update_policy(log_probs, returns) == pytest.approx(expected, rel=1e-5)


class _TimeoutEnv:
    """Never terminates: truncated after 3 steps."""

    def reset(self, seed=None):
        self.t = 0
        return 0, {}

    def step(self, action):
        self.t += 1
        return 0, -0.1, False, self.t >= 3, {"collision": False, "collectibles_count": 0}


def test_truncation_is_not_counted_as_success() -> None:
    agent = REINFORCEAgent(seed=0)
    history = agent.train(_TimeoutEnv(), num_episodes=3, seed=0)
    assert history["episode_steps"] == [3, 3, 3]
    assert history["episode_success"] == [0.0, 0.0, 0.0]
    assert agent.evaluate(_TimeoutEnv(), num_episodes=2)["success_rate"] == 0.0


def test_evaluation_does_not_build_autograd_graph() -> None:
    agent = REINFORCEAgent(seed=0)
    action = agent.select_action(0, deterministic=True)
    assert action in (0, 1, 2, 3)
    assert all(p.grad is None for p in agent.policy.parameters())


def test_training_learns_and_greedy_policy_reaches_goal() -> None:
    from src.utils.seeding import set_global_seed

    set_global_seed(46)
    env = GridworldEnv()
    agent = REINFORCEAgent(lr=1e-3, seed=46)
    history = agent.train(env, num_episodes=3000, seed=46)
    early = sum(history["episode_success"][:200]) / 200
    late = sum(history["episode_success"][-200:]) / 200
    assert late > early and late >= 0.9
    results = agent.evaluate(env, num_episodes=3)
    assert results["success_rate"] == 1.0
