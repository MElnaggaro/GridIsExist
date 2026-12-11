"""Matplotlib figures for the RL comparison. Every figure is built from files in results/....."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from src.env.gridworld import (  # noqa: E402
    ACTION_DELTAS,
    COLLECTIBLES,
    GOAL_POS,
    GRID_COLS,
    GRID_ROWS,
    NUM_MASKS,
    OBSTACLES,
    START_POS,
    GridworldEnv,
)
from src.eval.metrics import mean_std_curve, read_csv_rows, rolling_mean  # noqa: E402

DPI = 300
ALGO_ORDER = ["value_iteration", "q_learning", "reinforce"]
LABELS = {
    "value_iteration": "Value Iteration",
    "q_learning": "Q-Learning",
    "reinforce": "REINFORCE",
}
COLORS = {"value_iteration": "#2ca02c", "q_learning": "#1f77b4", "reinforce": "#d62728"}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": DPI,
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig: plt.Figure, path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# ----------------------------------------------------------------- learning curves
def _plot_mean_band(ax, x, curves, color, label, window, raw_alpha=0.3):
    smooth = np.stack([rolling_mean(c, window) for c in curves])
    mean, std = mean_std_curve(smooth)
    for i, line in enumerate(smooth):
        ax.plot(x, line, color=color, lw=0.7, alpha=raw_alpha,
                label="Individual seeds" if i == 0 else None)
    ax.plot(x, mean, color=color, lw=2.2, label=f"{label} mean (n={len(smooth)} seeds)")
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2, label="±1 std across seeds")


def plot_training_reward_curves(curves: Dict[str, Any], algo: str, out_path, window: int = 50) -> Path:
    rewards = np.asarray(curves[algo]["episode_rewards"], dtype=float)
    x = np.arange(1, rewards.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_mean_band(ax, x, rewards, COLORS[algo], LABELS[algo], window)
    ax.set_title(f"{LABELS[algo]}: training episode reward")
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Episode reward ({window}-episode moving average)")
    ax.legend(loc="lower right")
    return _save(fig, out_path)


def plot_success_curves(curves: Dict[str, Any], out_path, window: int = 100) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo in ("q_learning", "reinforce"):
        succ = np.asarray(curves[algo]["episode_success"], dtype=float)
        x = np.arange(1, succ.shape[1] + 1)
        smooth = np.stack([rolling_mean(c, window) for c in succ])
        mean, std = mean_std_curve(smooth)
        ax.plot(x, mean, color=COLORS[algo], lw=2.2, label=f"{LABELS[algo]} mean (n={len(smooth)} seeds)")
        ax.fill_between(x, mean - std, mean + std, color=COLORS[algo], alpha=0.2)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Training success rate vs. episodes")
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Goal-reaching rate ({window}-episode moving average)")
    ax.legend(loc="lower right")
    ax.text(0.01, 0.02, "Shaded: ±1 std across seeds. Training-time behaviour (includes exploration).",
            transform=ax.transAxes, fontsize=8, color="gray")
    return _save(fig, out_path)


def plot_vi_convergence(curves: Dict[str, Any], out_path) -> Path:
    vi = curves["value_iteration"]
    deltas = np.asarray(vi["deltas"], dtype=float)
    it = np.arange(1, deltas.size + 1)
    pos = deltas > 0
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(it[pos], deltas[pos], marker="o", ms=4, color=COLORS["value_iteration"],
                label="Bellman residual (max |V_new - V_old|)")
    ax.axhline(vi["theta"], color="black", ls="--", lw=1, label=f"Threshold θ = {vi['theta']:g}")
    ax.set_title(f"Value Iteration convergence ({int(vi['iterations'])} iterations)")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Bellman residual (log scale)")
    if (~pos).any():
        ax.text(0.99, 0.02, "Final residual is exactly 0 (not drawn on log axis)",
                transform=ax.transAxes, ha="right", fontsize=8, color="gray")
    ax.legend()
    return _save(fig, out_path)


# ----------------------------------------------------------------- grid figures
def _grid_values(V: np.ndarray, mask: int) -> np.ndarray:
    grid = np.zeros((GRID_ROWS, GRID_COLS))
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            grid[r, c] = V[GridworldEnv.encode_state(r, c, mask)]
    return grid


def _mask_title(mask: int) -> str:
    return f"C0 {'collected' if mask & 1 else 'not collected'}, C1 {'collected' if mask & 2 else 'not collected'}"


def plot_value_heatmap(V: Sequence[float], out_path) -> Path:
    V = np.asarray(V, dtype=float)
    blocked = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
    for r, c in OBSTACLES | {GOAL_POS}:
        blocked[r, c] = True
    grids = [np.ma.masked_where(blocked, _grid_values(V, m)) for m in range(NUM_MASKS)]
    vmin = min(g.min() for g in grids)
    vmax = max(g.max() for g in grids)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#d9d9d9")

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    im = None
    for m, ax in enumerate(axes.ravel()):
        im = ax.imshow(grids[m], cmap=cmap, vmin=vmin, vmax=vmax)
        ax.grid(False)
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                if (r, c) in OBSTACLES:
                    ax.text(c, r, "X", ha="center", va="center", color="#555555", fontweight="bold")
                elif (r, c) == GOAL_POS:
                    ax.text(c, r, "G", ha="center", va="center", color="black", fontweight="bold")
                else:
                    norm = (grids[m][r, c] - vmin) / (vmax - vmin + 1e-12)
                    ax.text(c, r, f"{grids[m][r, c]:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if norm < 0.5 else "black")
        ax.set_xticks(range(GRID_COLS))
        ax.set_yticks(range(GRID_ROWS))
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        ax.set_title(f"mask={m:02b}: {_mask_title(m)}", fontsize=10)
    fig.suptitle("Value Iteration: optimal state-value function V*(s)", fontsize=14, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85)
    cbar.set_label("V*(s)")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _draw_policy(ax, policy: Sequence[int], mask: int, title: str, color: str) -> None:
    ax.set_xlim(-0.5, GRID_COLS - 0.5)
    ax.set_ylim(GRID_ROWS - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.grid(False)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            pos = (r, c)
            face, tag = "white", ""
            if pos in OBSTACLES:
                face = "#4d4d4d"
            elif pos == GOAL_POS:
                face, tag = "#b7e4c7", "G"
            elif pos in COLLECTIBLES:
                bit = 1 << COLLECTIBLES[pos]
                face = "#eeeeee" if mask & bit else "#ffe08a"
                tag = f"C{COLLECTIBLES[pos]}"
            elif pos == START_POS:
                face, tag = "#cfe2ff", "S"
            ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, facecolor=face, edgecolor="#999999", lw=0.8))
            if pos in OBSTACLES:
                continue
            if tag:
                ax.text(c - 0.42, r - 0.34, tag, fontsize=7, fontweight="bold", va="center", ha="left")
            if pos == GOAL_POS:
                continue
            action = int(policy[GridworldEnv.encode_state(r, c, mask)])
            dr, dc = ACTION_DELTAS[action]
            ax.annotate("", xy=(c + 0.3 * dc, r + 0.3 * dr), xytext=(c - 0.3 * dc, r - 0.3 * dr),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8))
    ax.set_xticks(range(GRID_COLS))
    ax.set_yticks(range(GRID_ROWS))
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title(title, fontsize=10)


def plot_policy_all_masks(policy: Sequence[int], algo: str, out_path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for m, ax in enumerate(axes.ravel()):
        _draw_policy(ax, policy, m, f"mask={m:02b}: {_mask_title(m)}", COLORS[algo])
    fig.suptitle(f"{LABELS[algo]}: learned greedy policy (arrows = chosen action)",
                 fontsize=14, fontweight="bold")
    return _save(fig, out_path)


def plot_policy_comparison(policies: Dict[str, Any], out_path, mask: int = 0) -> Path:
    """VI vs. first training seed of Q-Learning / REINFORCE, for one collectible mask."""
    entries = [("value_iteration", policies["value_iteration"], "optimal")]
    for algo in ("q_learning", "reinforce"):
        seed = sorted(policies[algo], key=int)[0]
        entries.append((algo, policies[algo][seed], f"train seed {seed}"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    for ax, (algo, pol, note) in zip(axes, entries):
        _draw_policy(ax, pol, mask, f"{LABELS[algo]} ({note})", COLORS[algo])
    fig.suptitle(f"Greedy policies compared (mask={mask:02b}: {_mask_title(mask)})",
                 fontsize=14, fontweight="bold")
    return _save(fig, out_path)


# ----------------------------------------------------------------- comparison bars
PANELS = [
    ("mean_reward", "Mean episode reward", False),
    ("success_rate", "Goal-reaching success rate", False),
    ("mean_length", "Mean episode length (steps)", False),
    ("mean_collectibles", "Mean collectibles collected", False),
    ("mean_collisions", "Mean collisions per episode", False),
    ("train_time_sec", "Training time (s, log scale)", True),
]


def plot_comparison(summary_rows: List[Dict[str, Any]], eval_rows: List[Dict[str, Any]], out_path) -> Path:
    by_algo = {r["algorithm"]: r for r in summary_rows}
    algos = [a for a in ALGO_ORDER if a in by_algo]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    rng = np.random.default_rng(0)  # jitter only (cosmetic)
    for ax, (metric, title, log) in zip(axes.ravel(), PANELS):
        for i, algo in enumerate(algos):
            mean = by_algo[algo][f"{metric}_mean"]
            std = by_algo[algo][f"{metric}_std"]
            yerr = [[min(std, mean * 0.999) if log else std], [std]]
            ax.bar(i, mean, yerr=yerr, capsize=5, color=COLORS[algo], alpha=0.8,
                   label=LABELS[algo], error_kw={"lw": 1.5})
            vals = [r[metric] for r in eval_rows if r["algorithm"] == algo]
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=16, color="black",
                       alpha=0.6, zorder=3, label="Individual runs" if (i == 1 and metric == PANELS[0][0]) else None)
        ax.set_xticks(range(len(algos)))
        ax.set_xticklabels([LABELS[a] for a in algos], rotation=10)
        ax.set_ylabel(title)
        ax.set_title(title, fontsize=11)
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)  # all plotted metrics are non-negative counts/rates
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.suptitle("Algorithm comparison on the canonical 6x6 Gridworld\n"
                 "Bars: mean across training seeds; error bars: ±1 std; dots: individual runs "
                 "(Value Iteration is deterministic: single run)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


BONUS_ORDER = [
    "value_iteration",
    "q_learning",
    "reinforce",
]
BONUS_LABELS = {
    "value_iteration": "Value Iteration (Frozen)",
    "q_learning": "Q-Learning (Frozen)",
    "reinforce": "REINFORCE (Frozen)",
}
BONUS_COLORS = {
    "value_iteration": "#2ca02c",
    "q_learning": "#1f77b4",
    "reinforce": "#d62728",
}


def plot_bonus_robustness_comparison(summary_rows: List[Dict[str, Any]], out_path: Union[str, Path]) -> Path:
    """Grouped bar chart of success rate and mean return across baseline + 3 unseen variants (frozen policies)."""
    apply_style()
    variants: List[str] = []
    variant_labels: Dict[str, str] = {}
    for row in summary_rows:
        v = str(row["variant"])
        if v not in variants:
            variants.append(v)
            variant_labels[v] = str(row.get("variant_short_label", row.get("variant_label", v)))

    algos = [a for a in BONUS_ORDER if any(r["algorithm"] == a for r in summary_rows)]
    lookup = {(str(r["variant"]), str(r["algorithm"])): r for r in summary_rows}

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6))
    x = np.arange(len(variants))
    width = 0.78 / max(1, len(algos))

    specs = [
        ("success_rate", "Goal-reaching success rate", (0.0, 1.12)),
        ("mean_reward", "Mean episode return", None),
    ]
    for ax, (metric, ylabel, ylim) in zip(axes, specs):
        for idx, algo in enumerate(algos):
            offset = (idx - (len(algos) - 1) / 2.0) * width
            means = [float(lookup[(v, algo)][f"{metric}_mean"]) for v in variants]
            # Use inter-seed std (falling back to pooled 95% CI when inter-seed std is 0 on stochastic variants)
            errs = []
            for v in variants:
                row = lookup[(v, algo)]
                inter_std = float(row.get(f"{metric}_std", 0.0))
                pooled_ci = float(row.get(f"pooled_{metric}_ci95_half", 0.0))
                errs.append(inter_std if inter_std > 0.0 else pooled_ci)
            bars = ax.bar(
                x + offset,
                means,
                width=width * 0.90,
                yerr=errs,
                capsize=3.5,
                color=BONUS_COLORS.get(algo, "#555555"),
                alpha=0.88,
                label=BONUS_LABELS.get(algo, algo),
                error_kw={"lw": 1.3},
            )
            for bar, val, err in zip(bars, means, errs):
                va = "bottom" if val >= 0 else "top"
                if metric == "success_rate":
                    ypos = val + err + 0.02
                else:
                    ypos = (val + err + 0.35) if val >= 0 else (val - err - 0.35)
                txt = f"{val*100:.0f}%" if metric == "success_rate" else f"{val:.2f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    ypos,
                    txt,
                    ha="center",
                    va=va,
                    fontsize=7.8,
                    fontweight="bold",
                    color="#1e293b",
                )
        if metric == "mean_reward":
            ax.axhline(0.0, color="#666666", lw=0.9, ls="--")
            ax.set_ylim(-14.2, 13.8)
        ax.set_xticks(x)
        ax.set_xticklabels([variant_labels[v] for v in variants], rotation=10, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=12)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(axis="x", visible=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=10, frameon=False)
    fig.suptitle(
        "Held-out robustness across unseen single-factor variants (5 seeds × 100 episodes/seed; frozen policies)\n"
        "Zero retraining, fine-tuning, or re-planning — error bars: ±1 inter-seed std (or 95% CI when deterministic across seeds)",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_bonus_robustness_deltas(summary_rows: List[Dict[str, Any]], out_path: Union[str, Path]) -> Path:
    """Grouped bar chart of performance change (Delta Return & Delta Success) vs. original baseline."""
    apply_style()
    variants: List[str] = []
    variant_labels: Dict[str, str] = {}
    for row in summary_rows:
        v = str(row["variant"])
        if v == "original_baseline":
            continue
        if v not in variants:
            variants.append(v)
            variant_labels[v] = str(row.get("variant_short_label", row.get("variant_label", v)))

    algos = [a for a in BONUS_ORDER if any(r["algorithm"] == a for r in summary_rows)]
    lookup = {(str(r["variant"]), str(r["algorithm"])): r for r in summary_rows}

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4))
    x = np.arange(len(variants))
    width = 0.76 / max(1, len(algos))

    specs = [
        ("delta_reward", "Change in mean return (Δ vs. baseline)", False),
        ("delta_success_pp", "Change in success rate (Δ percentage points)", True),
    ]
    for ax, (col_name, ylabel, is_pp) in zip(axes, specs):
        for idx, algo in enumerate(algos):
            offset = (idx - (len(algos) - 1) / 2.0) * width
            vals = [float(lookup[(v, algo)][col_name]) for v in variants]
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.90,
                color=BONUS_COLORS.get(algo, "#555555"),
                alpha=0.88,
                label=BONUS_LABELS.get(algo, algo),
            )
            for bar, val in zip(bars, vals):
                va = "bottom" if val >= 0 else "top"
                pad = 0.6 if is_pp else 0.25
                ypos = val + pad if val >= 0 else val - pad
                txt = f"{val:+.1f}pp" if is_pp else f"{val:+.2f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    ypos,
                    txt,
                    ha="center",
                    va=va,
                    fontsize=8.2,
                    fontweight="bold",
                    color="#1e293b",
                )
        ax.axhline(0.0, color="#1e293b", lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([variant_labels[v] for v in variants], rotation=8, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel, fontsize=12)
        if is_pp:
            ax.set_ylim(-55, 10)
        else:
            ymin = min(float(r[col_name]) for r in summary_rows if r["variant"] != "original_baseline")
            ymax = max(float(r[col_name]) for r in summary_rows if r["variant"] != "original_baseline")
            ax.set_ylim(min(-2.5, ymin - 2.5), max(1.8, ymax + 1.8))
        ax.grid(axis="x", visible=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=10, frameon=False)
    fig.suptitle(
        "Performance change (Δ = Variant − Original Baseline) for strictly frozen policies\n"
        "Negative values indicate degradation; positive Δ on V1 (VI) reflects shorter random starts",
        fontsize=11.8,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_bonus_robustness(summary_rows: List[Dict[str, Any]], out_path: Union[str, Path]) -> Path:
    """Backward-compatible wrapper generating the main bonus comparison figure."""
    return plot_bonus_robustness_comparison(summary_rows, out_path)


# ----------------------------------------------------------------- driver
def generate_all_figures(results_dir: Union[str, Path], reward_window: int = 50, success_window: int = 100) -> List[Path]:
    """Build every required figure from the files saved in ``results_dir``."""
    apply_style()
    results = Path(results_dir)
    fig_dir = results / "figures"
    curves = json.loads((results / "training_curves.json").read_text(encoding="utf-8"))
    policies = json.loads((results / "policies.json").read_text(encoding="utf-8"))
    vi = json.loads((results / "value_iteration.json").read_text(encoding="utf-8"))
    eval_rows = read_csv_rows(results / "eval_per_seed.csv")
    summary_rows = read_csv_rows(results / "comparison_summary.csv")

    out = [
        plot_training_reward_curves(curves, "q_learning", fig_dir / "q_learning_training_reward.png", reward_window),
        plot_training_reward_curves(curves, "reinforce", fig_dir / "reinforce_training_reward.png", reward_window),
        plot_success_curves(curves, fig_dir / "success_rate_vs_episodes.png", success_window),
        plot_vi_convergence(curves, fig_dir / "value_iteration_convergence.png"),
        plot_value_heatmap(vi["V"], fig_dir / "value_function_heatmap.png"),
        plot_policy_all_masks(policies["value_iteration"], "value_iteration", fig_dir / "policy_value_iteration.png"),
        plot_policy_comparison(policies, fig_dir / "policy_comparison.png"),
        plot_comparison(summary_rows, eval_rows, fig_dir / "algorithm_comparison.png"),
    ]
    bonus_csv = results / "bonus_robustness_summary.csv"
    if bonus_csv.exists():
        b_rows = read_csv_rows(bonus_csv)
        out.append(plot_bonus_robustness_comparison(b_rows, fig_dir / "bonus_robustness_comparison.png"))
        out.append(plot_bonus_robustness_deltas(b_rows, fig_dir / "bonus_robustness_deltas.png"))
        out.append(plot_bonus_robustness_comparison(b_rows, fig_dir / "bonus_robustness.png"))
    return out