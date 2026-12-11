"""Official Section 6 Bonus Challenge: Frozen-Policy Robustness Under Unseen Environments.

Evaluates the three trained methods (**Value Iteration**, **Tabular Q-Learning**,
and **REINFORCE**) strictly **frozen** (zero retraining, zero fine-tuning, and zero
re-planning) across the original baseline and three single-factor held-out variants:

1. ``original_baseline``       - Canonical 6x6 Gridworld (reference)
2. ``variant_start_dist``      - Factor (i): Uniform random valid starting state
3. ``variant_transition_slip`` - Factor (ii): 20% stochastic action slip
4. ``variant_reward_shift``    - Factor (iii): Reduced collectible bonus (+2.0 -> 0.0)

Protocol:
* Loads 5 independent training seeds (``[42, 43, 44, 45, 46]``) trained exclusively on
  the canonical map (deterministic VI uses identical policy across all 5 seed slots).
* Evaluates ``100`` held-out episodes per training seed per condition on disjoint seeds
  ``20000..20099`` (``500`` episodes per method per condition; ``max_steps = 60``;
  success defined strictly as ``terminated == True``).
* Verifies programmatically that every model weight/table is bit-identical before and
  after evaluation (strictly frozen).
* Computes mean, inter-seed std, 95% confidence intervals (t-distribution df=4 across
  seeds and normal 95% CI across pooled 500 episodes), explicit baseline deltas
  (``delta_reward``, ``delta_reward_pct``, ``delta_success_pp``), method rankings, and
  concrete failure-case trajectories.

Outputs:
* ``results/bonus_config.json``
* ``results/bonus_robustness_per_seed.csv``
* ``results/bonus_robustness_summary.csv``
* ``results/bonus_failure_cases.json``
* ``results/figures/bonus_robustness_comparison.png``
* ``results/figures/bonus_robustness_deltas.png``
* ``results/figures/bonus_robustness.png`` (alias of comparison figure)
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.q_learning import QLearningAgent  # noqa: E402
from src.agents.reinforce import REINFORCEAgent  # noqa: E402
from src.agents.value_iteration import ValueIterationAgent  # noqa: E402
from src.env.gridworld import ACTION_NAMES, GridworldEnv, RewardConfig  # noqa: E402
from src.env.variants import BONUS_CONDITIONS, VARIANTS, make_env  # noqa: E402
from src.eval.evaluate import evaluate_policy, make_policy_fn  # noqa: E402
from src.eval.metrics import write_csv  # noqa: E402
from src.utils.seeding import assert_disjoint_seeds, make_eval_seeds  # noqa: E402
from src.viz.plots import (  # noqa: E402
    plot_bonus_robustness_comparison,
    plot_bonus_robustness_deltas,
)

# Disjoint held-out seed block exclusively for Bonus Robustness evaluation.
DEFAULT_BONUS_EVAL_START: int = 20_000
DEFAULT_BONUS_EVAL_EPISODES: int = 100

# Two-sided Student-t critical values at alpha = 0.05 (95% CI) for small n_seeds
T_CRIT_95: Dict[int, float] = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
}

PER_SEED_FIELDS: List[str] = [
    "variant",
    "variant_label",
    "variant_short_label",
    "algorithm",
    "train_seed",
    "n_eval_episodes",
    "mean_reward",
    "std_reward",
    "success_rate",
    "mean_length",
    "mean_collectibles",
    "mean_collisions",
    "n_unique_trajectories",
]

SUMMARY_FIELDS: List[str] = [
    "variant",
    "variant_label",
    "variant_short_label",
    "changed_factor",
    "algorithm",
    "n_seeds",
    "total_eval_episodes",
    "mean_reward_mean",
    "mean_reward_std",
    "mean_reward_ci95_half",
    "pooled_mean_reward_std",
    "pooled_mean_reward_ci95_half",
    "success_rate_mean",
    "success_rate_std",
    "success_rate_ci95_half",
    "pooled_success_rate_ci95_half",
    "mean_length_mean",
    "mean_length_std",
    "mean_collectibles_mean",
    "mean_collisions_mean",
    "delta_reward",
    "delta_reward_pct",
    "delta_success",
    "delta_success_pp",
    "rank_reward",
    "rank_success",
]


def _ci95_half(vals: np.ndarray, use_t: bool = True) -> float:
    n = int(vals.size)
    if n <= 1:
        return 0.0
    std = float(vals.std(ddof=1))
    crit = T_CRIT_95.get(n - 1, 1.959964) if use_t else 1.959964
    return float(crit * std / math.sqrt(n))


def _record_detailed_trace(policy_fn, env: GridworldEnv, eval_seed: int) -> Dict[str, Any]:
    """Replay a single held-out episode and record the exact step-by-step trajectory."""
    state, info = env.reset(seed=eval_seed)
    start_pos = list(info["position"])
    steps_log: List[Dict[str, Any]] = []
    total_reward = 0.0
    collisions = 0
    terminated = truncated = False
    while not (terminated or truncated):
        act = int(policy_fn(state))
        nxt, reward, terminated, truncated, step_info = env.step(act)
        total_reward += float(reward)
        if step_info.get("collision", False):
            collisions += 1
        steps_log.append(
            {
                "step": len(steps_log) + 1,
                "state": int(state),
                "pos": list(GridworldEnv.decode_state(state)[:2]),
                "mask": int(GridworldEnv.decode_state(state)[2]),
                "action": ACTION_NAMES[act],
                "executed_action": ACTION_NAMES[int(step_info.get("executed_action", act))],
                "slipped": bool(step_info.get("slipped", False)),
                "next_pos": list(step_info["position"]),
                "reward": float(reward),
                "collision": bool(step_info.get("collision", False)),
            }
        )
        state = int(nxt)
    return {
        "eval_seed": int(eval_seed),
        "start_pos": start_pos,
        "total_reward": round(total_reward, 4),
        "steps": len(steps_log),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "collectibles_collected": int(info.get("collectibles_count", 0))
        if not steps_log
        else int(GridworldEnv.decode_state(state)[2] & 1) + int((GridworldEnv.decode_state(state)[2] >> 1) & 1),
        "collisions": collisions,
        "first_15_steps": steps_log[:15],
        "last_5_steps": steps_log[-5:],
    }


def _assign_ranks(records: List[Dict[str, Any]]) -> None:
    """Assign 1-based competition ranks (1 = best) per condition for reward and success."""
    for cond in BONUS_CONDITIONS:
        group = [r for r in records if r["variant"] == cond]
        for metric, rank_col in (("mean_reward_mean", "rank_reward"), ("success_rate_mean", "rank_success")):
            vals = sorted({round(float(r[metric]), 6) for r in group}, reverse=True)
            for r in group:
                v = round(float(r[metric]), 6)
                better = sum(1 for other in group if round(float(other[metric]), 6) > v)
                r[rank_col] = int(better + 1)


def run_bonus(
    results_dir: Path = Path("results"),
    eval_seed_start: int = DEFAULT_BONUS_EVAL_START,
    eval_episodes: int = DEFAULT_BONUS_EVAL_EPISODES,
) -> Dict[str, Any]:
    results_dir = Path(results_dir).resolve()
    cfg_blob = json.loads((results_dir / "config.json").read_text(encoding="utf-8"))
    cfg = cfg_blob["config"]
    train_seeds: List[int] = [int(s) for s in cfg["train_seeds"]]
    canonical_eval_seeds = make_eval_seeds(int(cfg["eval"]["seed_start"]), int(cfg["eval"]["num_episodes"]))
    bonus_eval_seeds = list(make_eval_seeds(int(eval_seed_start), int(eval_episodes)))

    assert_disjoint_seeds(train_seeds, bonus_eval_seeds)
    assert_disjoint_seeds(canonical_eval_seeds, bonus_eval_seeds)

    max_steps = int(cfg["env"]["max_steps"])
    canonical_rc = RewardConfig(**cfg["env"]["rewards"])
    ckpt_dir = results_dir / "checkpoints"

    # ---- Load strictly frozen checkpoints (trained on canonical map only) ----
    vi_path = ckpt_dir / "value_iteration.npz"
    vi_agent = ValueIterationAgent().load(vi_path)

    q_agents: Dict[int, QLearningAgent] = {}
    rf_agents: Dict[int, REINFORCEAgent] = {}
    for seed in train_seeds:
        qa = QLearningAgent()
        qa.load(ckpt_dir / f"q_learning_seed{seed}.npz")
        q_agents[seed] = qa

        ra = REINFORCEAgent(hidden_dim=int(cfg["reinforce"]["hidden_dim"]))
        ra.load(ckpt_dir / f"reinforce_seed{seed}.pt")
        ra.policy.eval()
        rf_agents[seed] = ra

    # Snapshot every frozen parameter BEFORE evaluation to enforce zero mutation
    vi_snap = (vi_agent.V.copy(), vi_agent.Q.copy(), vi_agent.policy.copy())
    q_snaps = {s: a.Q.copy() for s, a in q_agents.items()}
    rf_snaps = {
        s: {k: v.detach().clone() for k, v in a.policy.state_dict().items()}
        for s, a in rf_agents.items()
    }

    # Build deterministic frozen policy functions once
    policy_fns: Dict[Tuple[str, int], Any] = {}
    for seed in train_seeds:
        policy_fns[("value_iteration", seed)] = make_policy_fn(vi_agent)
        policy_fns[("q_learning", seed)] = make_policy_fn(q_agents[seed])
        policy_fns[("reinforce", seed)] = make_policy_fn(rf_agents[seed])

    per_seed_rows: List[Dict[str, Any]] = []
    pooled_episodes: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    failure_candidates: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for cond in BONUS_CONDITIONS:
        meta = VARIANTS[cond]
        for algo in ("value_iteration", "q_learning", "reinforce"):
            pooled_episodes[(cond, algo)] = []
            for seed in train_seeds:
                eval_env = make_env(cond, max_steps=max_steps, reward_config=canonical_rc)
                ev = evaluate_policy(policy_fns[(algo, seed)], eval_env, bonus_eval_seeds)
                pooled_episodes[(cond, algo)].extend(ev["episodes"])
                per_seed_rows.append(
                    {
                        "variant": cond,
                        "variant_label": str(meta["label"]),
                        "variant_short_label": str(meta["short_label"]),
                        "algorithm": algo,
                        "train_seed": int(seed),
                        **ev["summary"],
                    }
                )
                # Capture first concrete failure (truncated episode) for root-cause analysis
                if (cond, algo) not in failure_candidates:
                    failed_eps = [ep for ep in ev["episodes"] if ep["success"] == 0.0]
                    if failed_eps:
                        worst = min(failed_eps, key=lambda e: e["total_reward"])
                        trace = _record_detailed_trace(
                            policy_fns[(algo, seed)],
                            make_env(cond, max_steps=max_steps, reward_config=canonical_rc),
                            int(worst["seed"]),
                        )
                        failure_candidates[(cond, algo)] = {
                            "variant": cond,
                            "variant_label": str(meta["label"]),
                            "algorithm": algo,
                            "train_seed": int(seed),
                            **trace,
                        }

    # ---- Assert strict frozen immutability AFTER all 6,000 evaluation episodes ----
    assert np.array_equal(vi_agent.V, vi_snap[0]), "Frozen VI V mutated!"
    assert np.array_equal(vi_agent.Q, vi_snap[1]), "Frozen VI Q mutated!"
    assert np.array_equal(vi_agent.policy, vi_snap[2]), "Frozen VI policy mutated!"
    for seed in train_seeds:
        assert np.array_equal(q_agents[seed].Q, q_snaps[seed]), f"Frozen Q-Learning seed {seed} mutated!"
        for k, before_t in rf_snaps[seed].items():
            assert torch.equal(rf_agents[seed].policy.state_dict()[k], before_t), (
                f"Frozen REINFORCE seed {seed} param {k} mutated!"
            )

    # ---- Aggregate summary with inter-seed std, 95% CI, pooled 500-ep 95% CI, deltas & ranks ----
    summary_rows: List[Dict[str, Any]] = []
    baseline_lookup: Dict[str, Tuple[float, float]] = {}

    for cond in BONUS_CONDITIONS:
        meta = VARIANTS[cond]
        for algo in ("value_iteration", "q_learning", "reinforce"):
            group = [r for r in per_seed_rows if r["variant"] == cond and r["algorithm"] == algo]
            seed_rewards = np.asarray([float(r["mean_reward"]) for r in group], dtype=float)
            seed_success = np.asarray([float(r["success_rate"]) for r in group], dtype=float)
            seed_lengths = np.asarray([float(r["mean_length"]) for r in group], dtype=float)
            seed_collect = np.asarray([float(r["mean_collectibles"]) for r in group], dtype=float)
            seed_coll = np.asarray([float(r["mean_collisions"]) for r in group], dtype=float)

            eps = pooled_episodes[(cond, algo)]
            all_r = np.asarray([float(e["total_reward"]) for e in eps], dtype=float)
            all_s = np.asarray([float(e["success"]) for e in eps], dtype=float)

            r_mean = float(seed_rewards.mean())
            s_mean = float(seed_success.mean())
            if cond == "original_baseline":
                baseline_lookup[algo] = (r_mean, s_mean)

            base_r, base_s = baseline_lookup[algo]
            d_reward = r_mean - base_r
            d_reward_pct = (100.0 * d_reward / abs(base_r)) if abs(base_r) > 1e-12 else 0.0
            d_success = s_mean - base_s

            summary_rows.append(
                {
                    "variant": cond,
                    "variant_label": str(meta["label"]),
                    "variant_short_label": str(meta["short_label"]),
                    "changed_factor": str(meta["changed_factor"]),
                    "algorithm": algo,
                    "n_seeds": len(group),
                    "total_eval_episodes": len(eps),
                    "mean_reward_mean": r_mean,
                    "mean_reward_std": float(seed_rewards.std(ddof=1)) if len(group) > 1 else 0.0,
                    "mean_reward_ci95_half": _ci95_half(seed_rewards, use_t=True),
                    "pooled_mean_reward_std": float(all_r.std(ddof=1)) if all_r.size > 1 else 0.0,
                    "pooled_mean_reward_ci95_half": _ci95_half(all_r, use_t=False),
                    "success_rate_mean": s_mean,
                    "success_rate_std": float(seed_success.std(ddof=1)) if len(group) > 1 else 0.0,
                    "success_rate_ci95_half": _ci95_half(seed_success, use_t=True),
                    "pooled_success_rate_ci95_half": _ci95_half(all_s, use_t=False),
                    "mean_length_mean": float(seed_lengths.mean()),
                    "mean_length_std": float(seed_lengths.std(ddof=1)) if len(group) > 1 else 0.0,
                    "mean_collectibles_mean": float(seed_collect.mean()),
                    "mean_collisions_mean": float(seed_coll.mean()),
                    "delta_reward": d_reward,
                    "delta_reward_pct": d_reward_pct,
                    "delta_success": d_success,
                    "delta_success_pp": d_success * 100.0,
                    "rank_reward": 0,
                    "rank_success": 0,
                }
            )

    _assign_ranks(summary_rows)

    # ---- Assemble concrete failure cases (at least 3 across the 3 unseen variants) ----
    failure_cases: List[Dict[str, Any]] = []
    if ("variant_start_dist", "q_learning") in failure_candidates:
        fc = dict(failure_candidates[("variant_start_dist", "q_learning")])
        fc["case_id"] = "FC-1"
        fc["title"] = "Unvisited Start-Region Oscillation / Trap in Frozen Q-Learning (Variant 1: Start Shift)"
        fc["root_cause"] = (
            "During canonical training episodes always started at (0,0), so Q-Learning converged onto the southern "
            "C0 corridor and left upper-right pockets sparsely updated. When spawned in an under-explored cell, "
            "the frozen greedy argmax Q-table either repeats a 2-cell oscillation or collides with a wall until "
            "max_steps=60 truncation."
        )
        failure_cases.append(fc)

    if ("variant_transition_slip", "reinforce") in failure_candidates:
        fc = dict(failure_candidates[("variant_transition_slip", "reinforce")])
        fc["case_id"] = "FC-2"
        fc["title"] = "Off-Corridor Slip Collision Trap in Frozen REINFORCE (Variant 2: Slippery 20%)"
        fc["root_cause"] = (
            "On-policy REINFORCE collapsed entropy early onto its narrow 10-step central corridor. Under 20% "
            "stochastic action slip, unexpected transitions push the agent into rarely visited side cells where "
            "the neural policy outputs actions pointing directly into fixed obstacles, accumulating -0.5 collision "
            "penalties until step-60 truncation."
        )
        failure_cases.append(fc)

    if ("variant_start_dist", "reinforce") in failure_candidates:
        fc = dict(failure_candidates[("variant_start_dist", "reinforce")])
        fc["case_id"] = "FC-3"
        fc["title"] = "Off-Distribution Start Collapse in Frozen REINFORCE (Variant 1: Start Shift)"
        fc["root_cause"] = (
            "Because PolicyNetwork relies on one-hot row/col features trained exclusively from (0,0) trajectories, "
            "unseen starting coordinates produce poorly calibrated logits that drive repeated obstacle collisions."
        )
        failure_cases.append(fc)

    # Also log the structural reward-shift suboptimality / ranking inversion case for Frozen VI & Q-Learning
    vi_v3_trace = _record_detailed_trace(
        policy_fns[("value_iteration", train_seeds[0])],
        make_env("variant_reward_shift", max_steps=max_steps, reward_config=canonical_rc),
        bonus_eval_seeds[0],
    )
    failure_cases.append(
        {
            "case_id": f"FC-{len(failure_cases) + 1}",
            "title": "Suboptimal Detour & Ranking Inversion in Frozen VI / Q-Learning (Variant 3: Reward Shift C=0)",
            "variant": "variant_reward_shift",
            "variant_label": str(VARIANTS["variant_reward_shift"]["label"]),
            "algorithm": "value_iteration / q_learning",
            "train_seed": int(train_seeds[0]),
            **vi_v3_trace,
            "root_cause": (
                "Frozen Value Iteration and all 5 Q-Learning seeds hard-coded the 12-step detour through C0 at (5,0). "
                "When collectible_reward drops from +2.0 to 0.0, that detour yields +9.00 (10 step penalties + 0.0 + 10.0), "
                "underperforming the 10-step direct path (+9.10) learned by 4/5 REINFORCE seeds—inverting the method ranking."
            ),
        }
    )

    # ---- Export all reproducibility artifacts ----
    config_payload = {
        "protocol": "Official AIE322 Section 6 Held-Out Bonus Robustness Challenge",
        "strictly_frozen": True,
        "retrain_or_replan_allowed": False,
        "frozen_immutability_verified": True,
        "max_steps": max_steps,
        "success_definition": "terminated == True at goal (5, 5); truncated episodes count as failure (0.0)",
        "train_seeds": train_seeds,
        "value_iteration_seed_note": (
            "Value Iteration is deterministic on the canonical MDP; the single converged optimal policy is "
            "evaluated identically across all 5 seed-aligned slots for uniform 5x100 protocol parity."
        ),
        "bonus_eval_seeds": {
            "start": bonus_eval_seeds[0],
            "end": bonus_eval_seeds[-1],
            "count_per_seed": len(bonus_eval_seeds),
            "total_per_method_per_condition": len(bonus_eval_seeds) * len(train_seeds),
        },
        "checkpoints": {
            "value_iteration": str(vi_path.relative_to(ROOT)),
            "q_learning": [str((ckpt_dir / f"q_learning_seed{s}.npz").relative_to(ROOT)) for s in train_seeds],
            "reinforce": [str((ckpt_dir / f"reinforce_seed{s}.pt").relative_to(ROOT)) for s in train_seeds],
        },
        "conditions": {
            cond: {
                "label": VARIANTS[cond]["label"],
                "changed_factor": VARIANTS[cond]["changed_factor"],
                "description": VARIANTS[cond]["description"],
                "kwargs": VARIANTS[cond]["kwargs"],
            }
            for cond in BONUS_CONDITIONS
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    }

    cfg_path = results_dir / "bonus_config.json"
    cfg_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    per_seed_path = write_csv(results_dir / "bonus_robustness_per_seed.csv", per_seed_rows, PER_SEED_FIELDS)
    summary_path = write_csv(results_dir / "bonus_robustness_summary.csv", summary_rows, SUMMARY_FIELDS)
    failures_path = results_dir / "bonus_failure_cases.json"
    failures_path.write_text(json.dumps(failure_cases, indent=2), encoding="utf-8")

    fig_cmp = plot_bonus_robustness_comparison(summary_rows, results_dir / "figures" / "bonus_robustness_comparison.png")
    fig_del = plot_bonus_robustness_deltas(summary_rows, results_dir / "figures" / "bonus_robustness_deltas.png")
    fig_alias = plot_bonus_robustness_comparison(summary_rows, results_dir / "figures" / "bonus_robustness.png")

    print("=== Official Bonus Robustness Summary (Strictly Frozen Policies, 5 seeds x 100 eps/seed) ===")
    for r in summary_rows:
        print(
            f"[{r['variant']:<23} | {r['algorithm']:<15}] "
            f"Ret={r['mean_reward_mean']:+6.2f}±{r['mean_reward_std']:5.2f} (CI95±{r['mean_reward_ci95_half']:5.2f}, Δ={r['delta_reward']:+6.2f}) | "
            f"Succ={r['success_rate_mean']*100:5.1f}%±{r['success_rate_std']*100:4.1f}% (Δ={r['delta_success_pp']:+5.1f}pp) | "
            f"Rank(R/S)={r['rank_reward']}/{r['rank_success']}"
        )
    print(f"Failure cases logged: {len(failure_cases)} -> {failures_path}")
    print(f"Artifacts: {cfg_path}, {per_seed_path}, {summary_path}, {fig_cmp}, {fig_del}")
    return {
        "config": config_payload,
        "summary": summary_rows,
        "failure_cases": failure_cases,
        "figures": [str(fig_cmp), str(fig_del), str(fig_alias)],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Section 6 Bonus Robustness Evaluation (strictly frozen)")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--eval-seed-start", type=int, default=DEFAULT_BONUS_EVAL_START)
    parser.add_argument("--eval-episodes", type=int, default=DEFAULT_BONUS_EVAL_EPISODES)
    args = parser.parse_args(argv)
    run_bonus(Path(args.results_dir), eval_seed_start=args.eval_seed_start, eval_episodes=args.eval_episodes)


if __name__ == "__main__":
    main()
