# GridIsExist — Custom 6×6 Gridworld, From-Scratch RL Benchmark, Bonus Robustness & Pygame Studio

[![Course](https://img.shields.io/badge/Course-AIE322%20Advanced%20ML-0A66C2)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#)
[![MDP](https://img.shields.io/badge/MDP-6x6%20%7C%20144%20States%20%7C%204%20Actions-2EA44F)](#environment-specification--mdp-formulation)
[![GUI](https://img.shields.io/badge/GUI-Pygame%202D%2F3D%20RL%20Studio-6366F1)](#interactive-pygame-rl-studio)
[![Tests](https://img.shields.io/badge/Tests-72%20Passing-success)](#running-tests)

**GridIsExist** is a complete, end-to-end Reinforcement Learning game, multi-seed benchmark, held-out robustness study, and native **Pygame RL Studio** built **entirely from scratch** for **AIE322 — Advanced Machine Learning** (Alamein International University, Faculty of Computer Science & Engineering).

**Team Members:**
- **Mohammed Ayman** (`23101455`) — Environment & Formal MDP, Value Iteration (DP), Section 6 Bonus Robustness Challenge, Native Pygame RL Studio, Integration, Final Report & Slides
- **Jana Hegazy** (`23101377`) — Tabular Q-Learning, PyTorch REINFORCE, Global Seeding, Unified Multi-Seed Evaluation & 300-DPI Visualization Pipeline

---

## Project Overview

The project implements one custom deterministic **6×6 Gridworld MDP** supporting both **model-based planning** (`P[s][a]`) and **model-free interaction** (`reset()` / `step()`) to train, evaluate, and compare three core RL paradigms side-by-side:

1. **Dynamic Programming:** **Synchronous Value Iteration** *(NumPy, model-based)* — `src/agents/value_iteration.py`
2. **Temporal-Difference Learning:** **Tabular Q-Learning** *(NumPy, model-free TD(0))* — `src/agents/q_learning.py`
3. **Policy-Based Learning:** **Monte Carlo REINFORCE** *(PyTorch Policy Gradient, model-free)* — `src/agents/reinforce.py`
4. **Optional Bonus Challenge (§6 — Up to +5 Points):** Strictly **frozen-policy** robustness evaluation (`5 seeds × 100 episodes/seed = 500 episodes/method/condition`, zero retraining/re-planning) across **3 single-factor unseen variants** (`variant_start_dist`, `variant_transition_slip`, `variant_reward_shift`) with `std`, `95% CI`, baseline $\Delta$, ranking analysis, and logged failure cases — `src/env/variants.py` & `scripts/run_bonus_robustness.py`
5. **Interactive Pygame RL Studio:** Native 3-tab desktop GUI for manual play, live frozen-agent rollout, live wall editing, 60-FPS training curves, and 10-plot 300-DPI gallery — `src/gui/` & `scripts/run_gui.py`

![GridIsExist Pygame RL Studio](results/figures/gui_studio_preview.png)

---

## Interactive Pygame RL Studio

Launch the native desktop studio with one command:

```bash
python scripts/run_gui.py
# or equivalently:
python -m src.gui
```

- **Tab 1 — `Arena & Play` (2D & 3D Mode):** Toggle seamlessly between **3D Perspective View** (procedural 3D Autonomous Robot with facing/hop/collision/slip animations, beveled Sci-Fi Monolith obstacles, spinning golden Collectible crystals, glowing Emerald Goal Portal with light beam, 3D particle bursts, orbital camera drag/presets/`Q`/`E`/wheel zoom, and exact 3D ray-picked wall editing — press **`V`** or click **`2D`/`3D`**) and **2D Top-Down View**. Play manually (`Human Play` via Arrow Keys / `WASD`) or watch **Value Iteration** (defaults to *Frozen Canonical* for Section 6 Bonus demos, with optional sandbox *Re-plan* toggle), **Tabular Q-Learning** (`Seed 42..46`), or **REINFORCE** (`Seed 42..46`). Switch live between `Baseline`, `V1: Start Dist`, `V2: Slip 20%`, `V3: Reward C=0`, and `Blocked (4,2)`, toggle `Edit Walls: ON`, toggle Policy Arrows / Value Heatmap / Path Trail, inspect live state action-values (`Q*(s,a)`, `Q(s,a)`, `pi(a|s)`), and run 20-episode batch evaluations.
- **Tab 2 — `Live Training Lab`:** Train any algorithm live at 60 FPS with adjustable hyperparameters, live rolling reward & success curves, checkpoint saving, and one-click deployment to the Arena.
- **Tab 3 — `Benchmark & Plots`:** Inspect `comparison_summary.csv`, the Section 6 Bonus Robustness table (`Return ± Std`, `95% CI`, `Δ Return`, `Success`, `Δ Succ`, `Rank`), and browse all **10 high-resolution (300-DPI) figures**.

---

## Environment Specification & MDP Formulation

### Canonical 6×6 Gridworld Map

```text
     col 0  col 1  col 2  col 3  col 4  col 5
row 0:  S     .      .      X      .     C1
row 1:  .     X      .      X      .      .
row 2:  .     X      .      .      .      .
row 3:  .     .      X      X      .      .
row 4:  .     .      .      X      .      X
row 5:  C0    X      .      .      .      G
```

All **27 walkable cells** form a single connected component verified via BFS (`is_connected() == True`, `is_goal_reachable() == True`).

### Formal MDP Summary ($\gamma = 0.99, H = 60$)

| Component | Specification |
| :--- | :--- |
| **State Space ($\mathcal{S}$)** | `(row, col, collected_mask)` with 2-bit mask `00, 01, 10, 11` $\rightarrow$ **`144` states** (`104` reachable) |
| **Bijective Encoding** | `state_id = (row * 6 + col) * 4 + collected_mask` (`0..143`) — preserves the **Markov property** |
| **Action Space ($\mathcal{A}$)** | `0: LEFT (0, -1)` · `1: DOWN (+1, 0)` · `2: RIGHT (0, +1)` · `3: UP (-1, 0)` |
| **Transition Model ($P$)** | `P[state][action] = [(prob, next_state, reward, is_terminal), ...]` (`prob = 1.0` on canonical map) |
| **Reward Function ($R$)** | Mutually exclusive: Goal `(5,5)`: **`+10.0`** · First-time `C0`/`C1`: **`+2.0`** · Step: **`-0.1`** · Collision: **`-0.5`** |
| **Termination vs. Truncation** | `terminated = True` exclusively at Goal `(5,5)`; `truncated = True` at `max_steps = 60` if `not terminated` |

Full mathematical derivations, Mermaid state-transition diagrams, and flowcharts are in [`docs/mdp_spec.md`](docs/mdp_spec.md).

---

## Experimental Results & Bonus Robustness Summary

### 1. Canonical 6×6 Benchmark (`results/comparison_summary.csv`)

Trained on **5 independent seeds (`42..46`)** and evaluated greedily across **100 disjoint held-out episodes (`10000..10099`)**:

| Algorithm | Runs | Eval Mean Reward | Success Rate | Mean Steps | Collectibles | Collisions | Train Time (s) | Episodes $\to$ 90% Success |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Value Iteration** | `1` (DP) | **`11.00 ± 0.00`** | **`100%`** | `12.0` | `1.00` | `0.00` | **`0.0055 s`** *(19 iters)* | `n/a` *(DP)* |
| **Tabular Q-Learning** | `5` seeds | **`11.00 ± 0.00`** | **`100% ± 0%`** | `12.0 ± 0.0` | `1.00 ± 0.00` | `0.00` | `0.637 ± 0.009 s` | `267 ± 22` |
| **REINFORCE** | `5` seeds | `9.48 ± 0.85` | **`100% ± 0%`** | **`10.4 ± 0.9`** | `0.20 ± 0.45` | `0.00` | `33.017 ± 7.078 s` | **`218 ± 25`** |

### 2. Section 6 Bonus Robustness — Strictly Frozen Policies (`results/bonus_robustness_summary.csv`)

All three trained policies are **strictly frozen** (zero retraining, fine-tuning, or re-planning) and evaluated across **5 seeds × 100 held-out episodes = 500 episodes per method per condition** (`20000..20099`):

| Condition (Single Changed Factor) | Frozen Method | Return (Mean ± Std) | 95% CI *(Seed / Pooled)* | $\Delta$ Return | Success Rate | $\Delta$ Success | Rank |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original Baseline** *(Reference)* | VI / Q-Learning / REINFORCE | `11.00` / `11.00` / `9.48 ± 0.85` | `±0.00` / `±0.00` / `±1.06` | `0.00` | `100%` / `100%` / `100%` | `0.0 pp` | #1 / #1 / #3 |
| **V1: Start Shift** *(Random start)* | VI / Q-Learning / REINFORCE | **`11.10`** / `3.38 ± 3.41` / `-6.15 ± 5.45` | `±0.03`* / `±4.23` / `±6.77` | **`+0.10`** / `-7.62` / `-15.63` | **`100%`** / `61.0%` / `59.8%` | `0` / `-39.0` / `-40.2 pp` | **#1** / #2 / #3 |
| **V2: Slip 20%** *(Action slip)* | VI / Q-Learning / REINFORCE | **`10.22`** / `10.17` / `6.59 ± 0.29` | `±0.05`* / `±0.05`* / `±0.36` | **`-0.78`** / `-0.83` / `-2.89` | **`100%`** / **`100%`** / `96.8%` | `0` / `0` / `-3.2 pp` | **#1** / #2 / #3 |
| **V3: Reward Shift** *(`C=0`)* | VI / Q-Learning / REINFORCE | `9.00` / `9.00` / **`9.08 ± 0.04`** | `±0.00` / `±0.00` / `±0.06` | `-2.00` / `-2.00` / **`-0.40`** | `100%` / `100%` / `100%` | `0.0 pp` | #2 / #2 / **#1 (FLIP)** |

*\*Pooled 500-episode 95% CI shown where inter-seed std is `0.00`.* Full configs and 4 logged failure trajectories are saved in [`results/bonus_config.json`](results/bonus_config.json) and [`results/bonus_failure_cases.json`](results/bonus_failure_cases.json).

---

## Installation & Dependencies

Prerequisites: Python **3.10+**. Dependencies in [`requirements.txt`](requirements.txt): `numpy>=1.24.0`, `torch>=2.0.0`, `matplotlib>=3.7.0`, `seaborn>=0.12.0`, `pygame>=2.5.0`, `markdown>=3.5.0`, `pytest>=7.4.0`.

```bash
git clone https://github.com/MElnaggaro/GridIsExist.git
cd GridIsExist
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell (or: source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

---

## Running Every Component & Reproducing Experiments

```bash
# 1. Launch the interactive Pygame RL Studio (recommended live demo)
python scripts/run_gui.py

# 2. Run each RL algorithm independently
python -m src.agents.value_iteration --gamma 0.99 --theta 1e-6 --max-steps 60 --output-dir results
python -m src.agents.q_learning --episodes 3000 --alpha 0.1 --gamma 0.99 --eps-decay 0.998 --seed 42
python -m src.agents.reinforce --episodes 3000 --lr 1e-3 --gamma 0.99 --seed 42

# 3. Reproduce the full canonical 5-seed benchmark & 300-DPI figures (~3 min)
python scripts/run_experiments.py

# 4. Reproduce the Official Section 6 Bonus Robustness experiment (strictly frozen, 6,000 episodes, ~12s)
python scripts/run_bonus_robustness.py

# 5. Rebuild Report PDF and 13-Slide Presentation PDF
python scripts/build_pdfs.py
```

---

## Running Tests

```bash
pytest
```

Verified suite breakdown (**`72 passed`**):
- `tests/test_env.py` — **31** Gridworld environment, reward, truncation, connectivity & `P[s][a]` tests
- `tests/test_value_iteration.py` — **7** Value Iteration Bellman backup, hand-check & checkpoint tests
- `tests/test_q_learning.py` — **11** Q-Learning TD target, `_NoPEnv` zero-model guard & convergence tests
- `tests/test_reinforce.py` — **15** REINFORCE 14-dim encoding, return math, scale-only normalization & convergence tests
- `tests/test_bonus_variants.py` — **2** single-factor isolation, interface parity & frozen-policy immutability tests
- `tests/test_integration.py` — **6** cross-agent contract, artifact loading, variants & exhaustive Pygame 2D/3D GUI stress tests

---

## Official Project Deliverables

1. **Source Code & Run Instructions:** Complete repository + [`README.md`](README.md) & [`docs/mdp_spec.md`](docs/mdp_spec.md)
2. **Game Visualization & Demonstration:** Native Pygame RL Studio (`python scripts/run_gui.py`) + 10 high-resolution `300-DPI` plots in [`results/figures/`](results/figures/)
3. **Final Written Report & Presentation Slides:** [`report/AIE322_Report.md`](report/AIE322_Report.md), [`report/AIE322_Report.pdf`](report/AIE322_Report.pdf), [`docs/presentation_slides.pdf`](docs/presentation_slides.pdf), [`presentation/presentation_slides.md`](presentation/presentation_slides.md)
4. **Team Contribution Log:** [`docs/CONTRIBUTION_LOG.md`](docs/CONTRIBUTION_LOG.md) (**Mohammed Ayman `23101455`** & **Jana Hegazy `23101377`**)
