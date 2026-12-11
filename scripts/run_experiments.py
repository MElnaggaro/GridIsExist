"""Multi-seed experiment runner: train, evaluate, aggregate, plot and verify...

Usage (from the project root):
    python scripts/run_experiments.py                    # full run, default config
    python scripts/run_experiments.py --quick            # tiny smoke-test run
    python scripts/run_experiments.py --config my.json   # override defaults
    python scripts/run_experiments.py --plots-only       # rebuild figures from results/
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.q_learning import QLearningAgent  # noqa: E402
from src.agents.reinforce import REINFORCEAgent  # noqa: E402
from src.agents.value_iteration import ValueIterationAgent  # noqa: E402
from src.env.gridworld import NUM_STATES, GridworldEnv, RewardConfig  # noqa: E402
from src.eval.evaluate import evaluate_policy, make_policy_fn  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    EVAL_CSV_FIELDS,
    SUMMARY_METRICS,
    build_comparison_summary,
    episodes_to_threshold,
    read_csv_rows,
    summary_fields,
    write_csv,
)
from src.utils.seeding import assert_disjoint_seeds, make_eval_seeds, set_global_seed  # noqa: E402

DEFAULT_CONFIG: Dict[str, Any] = {
    "env": {"max_steps": 60, "rewards": dataclasses.asdict(RewardConfig())},
    "gamma": 0.99,
    "train_seeds": [42, 43, 44, 45, 46],
    "eval": {"seed_start": 10_000, "num_episodes": 100},
    "value_iteration": {"theta": 1e-6, "max_iterations": 10_000, "timing_repeats": 20},
    "q_learning": {
        "num_episodes": 3000, "alpha": 0.1, "eps_start": 1.0, "eps_min": 0.05,
        "eps_decay": 0.998, "decay_type": "exponential",
    },
    "reinforce": {"num_episodes": 3000, "lr": 1e-3, "hidden_dim": 64, "max_grad_norm": 1.0},
    "plots": {"reward_window": 50, "success_window": 100},
}

RL_ALGOS = ("q_learning", "reinforce")


# ----------------------------------------------------------------- helpers
def deep_update(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def build_env(cfg: Dict[str, Any]) -> GridworldEnv:
    """Identical env for every algorithm (training and evaluation use separate instances)."""
    return GridworldEnv(
        max_steps=cfg["env"]["max_steps"],
        reward_config=RewardConfig(**cfg["env"]["rewards"]),
    )


def _row(algo: str, seed: Any, ev: Dict[str, Any], train_time: float, **extra: Any) -> Dict[str, Any]:
    row = {"algorithm": algo, "train_seed": seed, "train_time_sec": train_time,
           "episodes_to_90pct_success": float("nan"),
           "vi_iterations": float("nan"), "vi_final_residual": float("nan")}
    row.update(ev["summary"])
    row.update(extra)
    return row


# ----------------------------------------------------------------- Value Iteration
def run_value_iteration(cfg, eval_seeds, ckpt_dir, curves, policies, results_dir) -> Dict[str, Any]:
    vi_cfg = cfg["value_iteration"]
    env = build_env(cfg)

    def new_agent() -> ValueIterationAgent:
        return ValueIterationAgent(env=env, gamma=cfg["gamma"], theta=vi_cfg["theta"],
                                   max_iterations=vi_cfg["max_iterations"])

    agent = new_agent()
    solved = agent.solve()

    # Repeat timing for a stable runtime estimate (one warm-up run is discarded).
    new_agent().solve()
    times = []
    for _ in range(int(vi_cfg["timing_repeats"])):
        timing_agent = new_agent()
        timing_agent.solve()
        times.append(timing_agent.train_time_sec)
    times_arr = np.asarray(times, dtype=float)

    agent.save(ckpt_dir / "value_iteration.npz")
    policy_fn = make_policy_fn(agent)
    ev = evaluate_policy(policy_fn, build_env(cfg), eval_seeds)

    curves["value_iteration"] = {
        "deltas": solved["deltas"],
        "iterations": solved["iterations"],
        "converged": solved["converged"],
        "final_residual": solved["final_delta"],
        "theta": vi_cfg["theta"],
        "gamma": cfg["gamma"],
        "timing_repeats_sec": times,
        "timing_mean_sec": float(times_arr.mean()),
        "timing_std_sec": float(times_arr.std(ddof=1)) if times_arr.size > 1 else 0.0,
        "timing_median_sec": float(np.median(times_arr)),
    }
    policies["value_iteration"] = [int(policy_fn(s)) for s in range(NUM_STATES)]
    (results_dir / "value_iteration.json").write_text(
        json.dumps({"V": agent.V.tolist(), "policy": agent.policy.tolist(),
                    "start_value": float(agent.V[0]), **{k: curves["value_iteration"][k] for k in
                    ("iterations", "converged", "final_residual", "theta", "gamma")}}, indent=2),
        encoding="utf-8")
    print(f"[VI] converged={solved['converged']} iters={solved['iterations']} "
          f"residual={solved['final_delta']:.3e} median_time={np.median(times_arr):.5f}s "
          f"| eval reward={ev['summary']['mean_reward']:.2f} success={ev['summary']['success_rate']:.2f}")
    return _row("value_iteration", "", ev, float(np.median(times_arr)),
                vi_iterations=solved["iterations"], vi_final_residual=solved["final_delta"])


# ----------------------------------------------------------------- Q-Learning / REINFORCE
def train_agent(algo: str, seed: int, cfg: Dict[str, Any], ckpt_dir: Path):
    set_global_seed(seed)
    env = build_env(cfg)
    if algo == "q_learning":
        p = cfg["q_learning"]
        agent = QLearningAgent(alpha=p["alpha"], gamma=cfg["gamma"], eps_start=p["eps_start"],
                               eps_min=p["eps_min"], eps_decay=p["eps_decay"],
                               decay_type=p["decay_type"], seed=seed)
        ext = ".npz"
    else:
        p = cfg["reinforce"]
        agent = REINFORCEAgent(lr=p["lr"], gamma=cfg["gamma"], hidden_dim=p["hidden_dim"],
                               max_grad_norm=p["max_grad_norm"], seed=seed)
        ext = ".pt"
    start = time.perf_counter()
    history = agent.train(env, num_episodes=p["num_episodes"], seed=seed)
    train_time = time.perf_counter() - start
    agent.save(ckpt_dir / f"{algo}_seed{seed}{ext}")
    return agent, history, train_time


def run_rl(algo, cfg, train_seeds, eval_seeds, ckpt_dir, curves, policies) -> List[Dict[str, Any]]:
    store: Dict[str, Any] = {"seeds": [], "train_time_sec": []}
    policies[algo] = {}
    rows = []
    for seed in train_seeds:
        agent, history, train_time = train_agent(algo, seed, cfg, ckpt_dir)
        store["seeds"].append(seed)
        store["train_time_sec"].append(train_time)
        for key, values in history.items():
            if key == "train_time_sec":  # cumulative per-episode timer; total is stored above
                continue
            store.setdefault(key, []).append([float(v) for v in values])

        policy_fn = make_policy_fn(agent)
        ev = evaluate_policy(policy_fn, build_env(cfg), eval_seeds)
        policies[algo][str(seed)] = [int(policy_fn(s)) for s in range(NUM_STATES)]
        conv = episodes_to_threshold(history["episode_success"], 0.9, cfg["plots"]["success_window"])
        rows.append(_row(algo, seed, ev, train_time, episodes_to_90pct_success=conv))
        s = ev["summary"]
        print(f"[{algo} seed={seed}] time={train_time:.1f}s eval reward={s['mean_reward']:.2f} "
              f"success={s['success_rate']:.2f} len={s['mean_length']:.1f} "
              f"collect={s['mean_collectibles']:.1f} coll={s['mean_collisions']:.1f}")
    curves[algo] = store
    return rows


# ----------------------------------------------------------------- outputs
def write_markdown_summary(summary: List[Dict[str, Any]], path: Path, cfg: Dict[str, Any]) -> None:
    def fmt(rec, m, nd=2):
        mean, std = rec[f"{m}_mean"], rec[f"{m}_std"]
        return "n/a" if np.isnan(mean) else f"{mean:.{nd}f} ± {std:.{nd}f}"

    lines = [
        "# Experimental summary (auto-generated from results/*.csv)", "",
        f"Environment: canonical 6x6 Gridworld, max_steps={cfg['env']['max_steps']}, gamma={cfg['gamma']}, "
        f"rewards={cfg['env']['rewards']}.",
        f"Training seeds: {cfg['train_seeds']}. Held-out evaluation seeds: "
        f"{cfg['eval']['seed_start']}..{cfg['eval']['seed_start'] + cfg['eval']['num_episodes'] - 1} "
        "(greedy policies).", "",
        "| Algorithm | Runs | Reward | Success | Length | Collectibles | Collisions | Train time (s) | Episodes to 90% success |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        lines.append(
            f"| {r['algorithm']} | {r['n_runs']} | {fmt(r, 'mean_reward')} | {fmt(r, 'success_rate')} | "
            f"{fmt(r, 'mean_length', 1)} | {fmt(r, 'mean_collectibles')} | {fmt(r, 'mean_collisions')} | "
            f"{fmt(r, 'train_time_sec', 3)} | {fmt(r, 'episodes_to_90pct_success', 0)} |")
    vi = next((r for r in summary if r["algorithm"] == "value_iteration"), None)
    if vi:
        lines += ["", f"Value Iteration converged in {int(vi['vi_iterations'])} iterations "
                  f"(final Bellman residual {vi['vi_final_residual']:.3e})."]
    lines += ["", "Notes:",
              "- ± is the sample std across independent training seeds. Value Iteration is deterministic (single run, std = 0).",
              "- The Gridworld is deterministic, so repeated evaluation episodes of a deterministic policy are identical; "
              "they are NOT independent samples. Variability is reported across training seeds only.",
              "- Training time for Value Iteration is the median of repeated runs; for RL it is wall-clock per seed."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_outputs(results_dir: Path) -> None:
    """Sanity checks that results files are consistent with each other."""
    cfg_blob = json.loads((results_dir / "config.json").read_text(encoding="utf-8"))
    cfg = cfg_blob["config"]
    curves = json.loads((results_dir / "training_curves.json").read_text(encoding="utf-8"))
    rows = read_csv_rows(results_dir / "eval_per_seed.csv")
    saved = read_csv_rows(results_dir / "comparison_summary.csv")
    problems: List[str] = []

    # 1) seeds are disjoint
    eval_seeds = make_eval_seeds(cfg["eval"]["seed_start"], cfg["eval"]["num_episodes"])
    assert_disjoint_seeds(cfg["train_seeds"], eval_seeds)

    # 2) row counts
    for algo in RL_ALGOS:
        n = sum(r["algorithm"] == algo for r in rows)
        if n != len(cfg["train_seeds"]):
            problems.append(f"{algo}: {n} rows, expected {len(cfg['train_seeds'])}")
        episodes = cfg[algo]["num_episodes"]
        for key in ("episode_rewards", "episode_success"):
            if any(len(c) != episodes for c in curves[algo][key]):
                problems.append(f"{algo}.{key}: curve length != {episodes}")
    if sum(r["algorithm"] == "value_iteration" for r in rows) != 1:
        problems.append("value_iteration should have exactly one row")

    # 3) summary == re-aggregated raw CSV
    fresh = build_comparison_summary(rows)
    if len(fresh) != len(saved):
        problems.append("comparison_summary.csv has a different number of rows")
    for f_rec, s_rec in zip(fresh, saved):
        for key, value in f_rec.items():
            other = s_rec[key]
            if isinstance(value, str):
                same = value == other
            else:
                same = bool(np.isclose(value, other, equal_nan=True, rtol=1e-9, atol=1e-12))
            if not same:
                problems.append(f"summary mismatch {f_rec['algorithm']}.{key}: {value} vs {other}")

    # 4) VI sanity + figures exist
    vi_row = next(r for r in rows if r["algorithm"] == "value_iteration")
    if vi_row["success_rate"] != 1.0:
        problems.append("Value Iteration policy did not reach the goal in every evaluation episode")
    expected = ["q_learning_training_reward", "reinforce_training_reward", "success_rate_vs_episodes",
                "value_iteration_convergence", "value_function_heatmap", "policy_value_iteration",
                "policy_comparison", "algorithm_comparison"]
    for name in expected:
        if not (results_dir / "figures" / f"{name}.png").exists():
            problems.append(f"missing figure: {name}.png")

    if problems:
        raise AssertionError("Verification failed:\n  - " + "\n  - ".join(problems))
    print("Verification passed: seeds disjoint, row counts OK, summary matches raw CSV, all figures present.")


# ----------------------------------------------------------------- main
def run_all(cfg: Dict[str, Any], out_dir: Path, skip_plots: bool = False) -> None:
    train_seeds = [int(s) for s in cfg["train_seeds"]]
    eval_seeds = make_eval_seeds(cfg["eval"]["seed_start"], cfg["eval"]["num_episodes"])
    assert_disjoint_seeds(train_seeds, eval_seeds)

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    curves: Dict[str, Any] = {}
    policies: Dict[str, Any] = {}

    rows = [run_value_iteration(cfg, eval_seeds, ckpt_dir, curves, policies, out_dir)]
    for algo in RL_ALGOS:
        rows += run_rl(algo, cfg, train_seeds, eval_seeds, ckpt_dir, curves, policies)

    # raw outputs
    (out_dir / "config.json").write_text(json.dumps({
        "config": cfg,
        "train_seeds": train_seeds,
        "eval_seeds": {"start": eval_seeds[0], "end": eval_seeds[-1], "count": len(eval_seeds)},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "torch": __import__("torch").__version__, "platform": platform.platform(),
                        "timestamp_utc": datetime.now(timezone.utc).isoformat()},
        "command": " ".join(sys.argv),
    }, indent=2), encoding="utf-8")
    (out_dir / "training_curves.json").write_text(json.dumps(curves), encoding="utf-8")
    (out_dir / "policies.json").write_text(json.dumps(policies), encoding="utf-8")
    write_csv(out_dir / "eval_per_seed.csv", rows, EVAL_CSV_FIELDS)

    # aggregated output, computed from the CSV on disk (not from in-memory values)
    summary = build_comparison_summary(read_csv_rows(out_dir / "eval_per_seed.csv"))
    write_csv(out_dir / "comparison_summary.csv", summary, summary_fields())
    write_markdown_summary(summary, out_dir / "experiment_summary.md", cfg)

    if not skip_plots:
        from src.viz.plots import generate_all_figures
        generate_all_figures(out_dir, cfg["plots"]["reward_window"], cfg["plots"]["success_window"])
        verify_outputs(out_dir)
    print(f"Done. Results in {out_dir}/")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train, evaluate and compare VI / Q-Learning / REINFORCE")
    p.add_argument("--config", type=str, help="JSON file overriding DEFAULT_CONFIG")
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--q-episodes", type=int)
    p.add_argument("--reinforce-episodes", type=int)
    p.add_argument("--train-seeds", type=int, nargs="+")
    p.add_argument("--eval-episodes", type=int)
    p.add_argument("--vi-repeats", type=int)
    p.add_argument("--quick", action="store_true", help="tiny run to smoke-test the pipeline")
    p.add_argument("--skip-plots", action="store_true")
    p.add_argument("--plots-only", action="store_true", help="rebuild figures + verify from existing results/")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if args.config:
        deep_update(cfg, json.loads(Path(args.config).read_text(encoding="utf-8")))
    if args.quick:
        cfg["q_learning"]["num_episodes"] = 300
        cfg["reinforce"]["num_episodes"] = 300
        cfg["value_iteration"]["timing_repeats"] = 3
        cfg["plots"]["success_window"] = 50
    if args.q_episodes:
        cfg["q_learning"]["num_episodes"] = args.q_episodes
    if args.reinforce_episodes:
        cfg["reinforce"]["num_episodes"] = args.reinforce_episodes
    if args.train_seeds:
        cfg["train_seeds"] = args.train_seeds
    if args.eval_episodes:
        cfg["eval"]["num_episodes"] = args.eval_episodes
    if args.vi_repeats:
        cfg["value_iteration"]["timing_repeats"] = args.vi_repeats

    out_dir = Path(args.output_dir)
    if args.plots_only:
        from src.viz.plots import generate_all_figures
        saved = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))["config"]
        generate_all_figures(out_dir, saved["plots"]["reward_window"], saved["plots"]["success_window"])
        verify_outputs(out_dir)
        return
    run_all(cfg, out_dir, skip_plots=args.skip_plots)


if __name__ == "__main__":
    main()