"""Metric helpers: per-run summaries, learning-curve utilities, aggregation, CSV IO ...."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

# Metrics aggregated across independent training seeds in comparison_summary.csv
SUMMARY_METRICS: List[str] = [
    "mean_reward",
    "std_reward",
    "success_rate",
    "mean_length",
    "mean_collectibles",
    "mean_collisions",
    "train_time_sec",
    "episodes_to_90pct_success",
]

EVAL_CSV_FIELDS: List[str] = [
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
    "train_time_sec",
    "episodes_to_90pct_success",
    "vi_iterations",
    "vi_final_residual",
]


# ----------------------------------------------------------------- per-run summary
def summarize_episodes(episodes: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Summarize a list of evaluation episodes.

    ``std_reward`` is the population std (ddof=0) over the evaluation episodes.
    On a deterministic env with a deterministic policy it is 0 by construction;
    ``n_unique_trajectories`` makes that explicit.
    """
    rewards = np.array([e["total_reward"] for e in episodes], dtype=float)
    return {
        "n_eval_episodes": int(len(episodes)),
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std(ddof=0)),
        "success_rate": float(np.mean([e["success"] for e in episodes])),
        "mean_length": float(np.mean([e["length"] for e in episodes])),
        "mean_collectibles": float(np.mean([e["collectibles"] for e in episodes])),
        "mean_collisions": float(np.mean([e["collisions"] for e in episodes])),
        "n_unique_trajectories": int(len({e["trajectory"] for e in episodes})),
    }


# ----------------------------------------------------------------- learning curves
def rolling_mean(values: Sequence[float], window: int) -> np.ndarray:
    """Trailing moving average (expanding window for the first ``window-1`` points)."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return x
    window = max(1, min(int(window), x.size))
    csum = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(1, x.size + 1)
    start = np.maximum(0, idx - window)
    return (csum[idx] - csum[start]) / (idx - start)


def mean_std_curve(curves: Sequence[Sequence[float]]):
    """Mean and sample std (ddof=1) across seeds, for equal-length curves."""
    arr = np.asarray(curves, dtype=float)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(mean)
    return mean, std


def episodes_to_threshold(
    success: Sequence[float], threshold: float = 0.9, window: int = 100
) -> float:
    """First episode (1-based) where the full-window rolling success rate >= threshold.

    Returns NaN if it never happens.
    """
    x = np.asarray(success, dtype=float)
    if x.size < window:
        return float("nan")
    rolled = rolling_mean(x, window)
    hits = np.flatnonzero(rolled[window - 1 :] >= threshold)
    return float(hits[0] + window) if hits.size else float("nan")


# ----------------------------------------------------------------- CSV IO
def _to_float(value: str) -> Union[float, str]:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return value


def write_csv(path: Union[str, Path], rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    return path


def read_csv_rows(path: Union[str, Path]) -> List[Dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return [{k: _to_float(v) for k, v in row.items()} for row in csv.DictReader(handle)]


# ----------------------------------------------------------------- aggregation
def build_comparison_summary(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregate ``eval_per_seed`` rows into one row per algorithm.

    Std is the sample std (ddof=1) across independent training seeds; it is 0.0
    for algorithms with a single run (Value Iteration is deterministic).
    """
    algorithms: List[str] = []
    for row in rows:
        if row["algorithm"] not in algorithms:
            algorithms.append(row["algorithm"])

    summary: List[Dict[str, Any]] = []
    for algo in algorithms:
        group = [r for r in rows if r["algorithm"] == algo]
        rec: Dict[str, Any] = {"algorithm": algo, "n_runs": len(group)}
        for metric in SUMMARY_METRICS:
            vals = np.array([r[metric] for r in group], dtype=float)
            valid = vals[~np.isnan(vals)]
            if valid.size == 0:
                rec[f"{metric}_mean"] = float("nan")
                rec[f"{metric}_std"] = float("nan")
            else:
                rec[f"{metric}_mean"] = float(valid.mean())
                rec[f"{metric}_std"] = float(valid.std(ddof=1)) if valid.size > 1 else 0.0
        reached = [r["episodes_to_90pct_success"] for r in group]
        rec["n_runs_reached_90pct"] = int(np.sum(~np.isnan(np.array(reached, dtype=float))))
        for extra in ("vi_iterations", "vi_final_residual"):
            vals = np.array([r.get(extra, float("nan")) for r in group], dtype=float)
            rec[extra] = float(vals[0]) if not np.isnan(vals[0]) else float("nan")
        summary.append(rec)
    return summary


def summary_fields() -> List[str]:
    fields = ["algorithm", "n_runs"]
    for metric in SUMMARY_METRICS:
        fields += [f"{metric}_mean", f"{metric}_std"]
    fields += ["n_runs_reached_90pct", "vi_iterations", "vi_final_residual"]
    return fields