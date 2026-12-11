"""Bonus robustness experiment: evaluate trained policies on unfamiliar game variants.

Loads the checkpoints saved by ``scripts/run_experiments.py`` (trained exclusively on
the canonical 6x6 Gridworld) and evaluates them without re-training across all
variants in :data:`src.env.variants.VARIANTS`:

* ``canonical``         - original deterministic map (reference baseline)
* ``slip_10``           - 10% stochastic action slip probability
* ``slip_20``           - 20% stochastic action slip probability
* ``random_start``      - uniform random walkable start position per episode
* ``blocked_corridor``  - extra obstacle at ``(4, 2)`` blocking the left corridor

Also evaluates ``value_iteration_replanned`` (Value Iteration solving the modified
transition table ``P`` of each variant) to contrast model-based re-planning against
frozen policies.

Outputs:
* ``results/bonus_robustness_per_seed.csv``
* ``results/bonus_robustness_summary.csv``
* ``results/figures/bonus_robustness.png``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.q_learning import QLearningAgent  # noqa: E402
from src.agents.reinforce import REINFORCEAgent  # noqa: E402
from src.agents.value_iteration import ValueIterationAgent  # noqa: E402
from src.env.gridworld import RewardConfig  # noqa: E402
from src.env.variants import VARIANTS, make_env  # noqa: E402
from src.eval.evaluate import evaluate_policy, make_policy_fn  # noqa: E402
from src.eval.metrics import write_csv  # noqa: E402
from src.utils.seeding import make_eval_seeds  # noqa: E402
from src.viz.plots import plot_bonus_robustness  # noqa: E402

PER_SEED_FIELDS: List[str] = [
    "variant",
    "variant_label",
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

METRICS: List[str] = [
    "mean_reward",
    "std_reward",
    "success_rate",
    "mean_length",
    "mean_collectibles",
    "mean_collisions",
]


def summary_fields() -> List[str]:
    fields = ["variant", "variant_label", "algorithm", "n_runs"]
    for m in METRICS:
        fields += [f"{m}_mean", f"{m}_std"]
    return fields


def aggregate_bonus(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    keys: List[tuple[str, str]] = []
    labels: Dict[str, str] = {}
    for r in rows:
        key = (str(r["variant"]), str(r["algorithm"]))
        if key not in keys:
            keys.append(key)
        labels[str(r["variant"])] = str(r["variant_label"])

    out: List[Dict[str, Any]] = []
    for variant, algo in keys:
        group = [r for r in rows if r["variant"] == variant and r["algorithm"] == algo]
        rec: Dict[str, Any] = {
            "variant": variant,
            "variant_label": labels[variant],
            "algorithm": algo,
            "n_runs": len(group),
        }
        for m in METRICS:
            vals = np.asarray([float(r[m]) for r in group], dtype=float)
            rec[f"{m}_mean"] = float(vals.mean())
            rec[f"{m}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
        out.append(rec)
    return out


def run_bonus(results_dir: Path = Path("results"), eval_episodes: int | None = None) -> Dict[str, Any]:
    cfg_blob = json.loads((results_dir / "config.json").read_text(encoding="utf-8"))
    cfg = cfg_blob["config"]
    train_seeds: List[int] = [int(s) for s in cfg["train_seeds"]]
    n_eval = int(eval_episodes or cfg["eval"]["num_episodes"])
    eval_seeds = make_eval_seeds(int(cfg["eval"]["seed_start"]), n_eval)
    max_steps = int(cfg["env"]["max_steps"])
    reward_cfg = RewardConfig(**cfg["env"]["rewards"])
    gamma = float(cfg["gamma"])
    theta = float(cfg["value_iteration"]["theta"])

    ckpt_dir = results_dir / "checkpoints"
    vi_frozen = ValueIterationAgent().load(ckpt_dir / "value_iteration.npz")

    q_agents: Dict[int, QLearningAgent] = {}
    rf_agents: Dict[int, REINFORCEAgent] = {}
    for seed in train_seeds:
        qa = QLearningAgent()
        qa.load(ckpt_dir / f"q_learning_seed{seed}.npz")
        q_agents[seed] = qa

        ra = REINFORCEAgent(hidden_dim=int(cfg["reinforce"]["hidden_dim"]))
        ra.load(ckpt_dir / f"reinforce_seed{seed}.pt")
        rf_agents[seed] = ra

    rows: List[Dict[str, Any]] = []
    for variant_key, meta in VARIANTS.items():
        label = str(meta["label"])

        # 1. Model-based VI re-planning on the modified environment's true P
        plan_env = make_env(variant_key, max_steps=max_steps, reward_config=reward_cfg)
        vi_replan = ValueIterationAgent(env=plan_env, gamma=gamma, theta=theta)
        vi_replan.solve()
        ev_replan = evaluate_policy(
            make_policy_fn(vi_replan),
            make_env(variant_key, max_steps=max_steps, reward_config=reward_cfg),
            eval_seeds,
        )
        rows.append(
            {
                "variant": variant_key,
                "variant_label": label,
                "algorithm": "value_iteration_replanned",
                "train_seed": "",
                **ev_replan["summary"],
            }
        )

        # 2. Frozen VI policy (trained on canonical map)
        ev_vi = evaluate_policy(
            make_policy_fn(vi_frozen),
            make_env(variant_key, max_steps=max_steps, reward_config=reward_cfg),
            eval_seeds,
        )
        rows.append(
            {
                "variant": variant_key,
                "variant_label": label,
                "algorithm": "value_iteration_frozen",
                "train_seed": "",
                **ev_vi["summary"],
            }
        )

        # 3. Frozen Q-Learning across 5 training seeds
        for seed in train_seeds:
            ev_q = evaluate_policy(
                make_policy_fn(q_agents[seed]),
                make_env(variant_key, max_steps=max_steps, reward_config=reward_cfg),
                eval_seeds,
            )
            rows.append(
                {
                    "variant": variant_key,
                    "variant_label": label,
                    "algorithm": "q_learning",
                    "train_seed": seed,
                    **ev_q["summary"],
                }
            )

        # 4. Frozen REINFORCE across 5 training seeds
        for seed in train_seeds:
            ev_rf = evaluate_policy(
                make_policy_fn(rf_agents[seed]),
                make_env(variant_key, max_steps=max_steps, reward_config=reward_cfg),
                eval_seeds,
            )
            rows.append(
                {
                    "variant": variant_key,
                    "variant_label": label,
                    "algorithm": "reinforce",
                    "train_seed": seed,
                    **ev_rf["summary"],
                }
            )

    summary = aggregate_bonus(rows)
    per_seed_path = write_csv(results_dir / "bonus_robustness_per_seed.csv", rows, PER_SEED_FIELDS)
    summary_path = write_csv(results_dir / "bonus_robustness_summary.csv", summary, summary_fields())
    fig_path = plot_bonus_robustness(summary, results_dir / "figures" / "bonus_robustness.png")

    for rec in summary:
        print(
            f"[{rec['variant']:<16} | {rec['algorithm']:<25}] "
            f"success={rec['success_rate_mean']:.2f}±{rec['success_rate_std']:.2f} "
            f"reward={rec['mean_reward_mean']:6.2f}±{rec['mean_reward_std']:5.2f} "
            f"len={rec['mean_length_mean']:4.1f}"
        )
    print(f"Saved: {per_seed_path}, {summary_path}, {fig_path}")
    return {"rows": rows, "summary": summary, "figure": str(fig_path)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run bonus robustness evaluation on unfamiliar Gridworld variants")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--eval-episodes", type=int, default=None)
    args = parser.parse_args(argv)
    run_bonus(Path(args.results_dir), eval_episodes=args.eval_episodes)


if __name__ == "__main__":
    main()
