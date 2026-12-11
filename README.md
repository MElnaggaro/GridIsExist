# GridIsExist — Custom 6×6 Gridworld, From-Scratch RL Benchmark & Pygame Studio

[![Course](https://img.shields.io/badge/Course-AIE322%20Advanced%20ML-0A66C2)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#)
[![MDP](https://img.shields.io/badge/MDP-6x6%20%7C%20144%20States%20%7C%204%20Actions-2EA44F)](#environment-specification--mdp-formulation)
[![GUI](https://img.shields.io/badge/GUI-Pygame%20RL%20Studio-6366F1)](#interactive-pygame-rl-studio)
[![Tests](https://img.shields.io/badge/Tests-68%20Passing-success)](#running-tests)

**GridIsExist** is a complete, end-to-end Reinforcement Learning game, benchmark pipeline, and interactive **Pygame RL Studio** built **entirely from scratch** for **AIE322 — Advanced Machine Learning** (Alamein International University, Faculty of Computer Science & Engineering).

It implements one custom deterministic **6×6 Gridworld MDP** supporting both **model-based planning** (`P[s][a]`) and **model-free interaction** (`reset()` / `step()`) to train, evaluate, and compare three foundational RL paradigms side-by-side:

1. **Dynamic Programming:** **Synchronous Value Iteration** *(NumPy, model-based)* — `src/agents/value_iteration.py`
2. **Temporal-Difference Learning:** **Tabular Q-Learning** *(NumPy, model-free TD(0))* — `src/agents/q_learning.py`
3. **Policy-Based Learning:** **Monte Carlo REINFORCE** *(PyTorch Policy Gradient, model-free)* — `src/agents/reinforce.py`
4. **Bonus Robustness Suite:** Evaluation on unfamiliar environment changes (`slip_10`, `slip_20`, `random_start`, `blocked_corridor`) — `src/env/variants.py` & `scripts/run_bonus_robustness.py`
5. **Interactive Pygame RL Studio:** Modern 3-tab desktop GUI for manual play, live agent rollout, live wall editing, 60-FPS live training curves, and 300-DPI plot inspection — `src/gui/` & `scripts/run_gui.py`

![GridIsExist Pygame RL Studio](results/figures/gui_studio_preview.png)

---

## Table of Contents

- [Interactive Pygame RL Studio](#interactive-pygame-rl-studio)
- [Environment Specification & MDP Formulation](#environment-specification--mdp-formulation)
- [Implemented RL Algorithms](#implemented-rl-algorithms)
- [Experimental Results & Bonus Robustness](#experimental-results--bonus-robustness)
- [Repository Directory Structure](#repository-directory-structure)
- [Installation & Dependencies](#installation--dependencies)
- [Running Each Algorithm, Pipeline & PDFs](#running-each-algorithm-pipeline--pdfs)
- [Running Tests](#running-tests)
- [Submission Deliverables & Documentation](#submission-deliverables--documentation)

---

## Interactive Pygame RL Studio

Launch the native desktop studio with one command:

```bash
python scripts/run_gui.py
# or equivalently:
python -m src.gui
```

### What You Can Do Inside the GUI
- **Tab 1 — `Arena & Play`:**
  - **Choose Controller:** Play manually (`Human Play` via **Arrow Keys** or **WASD**) or watch **Value Iteration**, **Tabular Q-Learning** (switch across seeds `42–46` or live-trained models), or **REINFORCE** (`42–46` or live-trained).
  - **Unfamiliar Variants & Live Map Editor:** Switch live between `Canonical`, `Slip 10%`, `Slip 20%`, `Random Start`, and `Blocked (4,2)`, or toggle **`Edit Walls: ON`** and click grid tiles to place/remove custom obstacles while toggling **`Model Re-planning`** for Value Iteration.
  - **Visual Overlays & Inspector:** Toggle directional **Policy Arrows**, **V/Q/Probability Heatmaps**, and **Path Trails**; inspect live horizontal bars of $Q^*(s,a)$, $Q(s,a)$, or $\pi_\theta(a \mid s)$ for the active state; run instant 20-episode batch evaluations.
- **Tab 2 — `Live Training Lab`:**
  - Select any algorithm (`Value Iteration`, `Q-Learning`, or `REINFORCE`), tune episodes, learning rate, $\gamma$, $\varepsilon$-decay / $\theta$,seed, and training variant, and watch **real-time reward and rolling success curves** update smoothly at 60 FPS.
  - Deploy your newly trained agent directly into the Arena with one click or save checkpoints to `results/checkpoints/`.
- **Tab 3 — `Benchmark & Plots`:**
  - Browse formatted tables from `results/comparison_summary.csv` and `results/bonus_robustness_summary.csv` alongside all **9 high-resolution (300-DPI) experiment figures**.

---

## Environment Specification & MDP Formulation

### Canonical 6×6 Gridworld Map

Coordinates are zero-indexed `(row, col)` with `9` fixed obstacles (`X`), `2` single-use collectibles (`C0`, `C1`), start `S`, and terminal goal `G`:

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

Full mathematical derivations, Mermaid state-transition diagrams, and flowcharts are documented in [`docs/mdp_spec.md`](docs/mdp_spec.md).

---

## Implemented RL Algorithms

| Algorithm | Module | Paradigm & Key Details |
| :--- | :--- | :--- |
| **Value Iteration** | `src/agents/value_iteration.py` | Model-based synchronous Bellman optimality backups over `env.P` ($\theta = 10^{-6}$, zero terminal bootstrapping, deterministic $\pi^*(s) = \arg\max_a Q^*(s,a)$). |
| **Tabular Q-Learning** | `src/agents/q_learning.py` | Model-free off-policy TD(0) over $Q \in \mathbb{R}^{144 \times 4}$ using only `reset()`/`step()` (never reads `env.P`), uniform random greedy tie-breaking, terminal vs. truncated targets, configurable $\varepsilon$-decay. |
| **REINFORCE** | `src/agents/reinforce.py` | Model-free Monte Carlo Policy Gradient in PyTorch: 14-dim `encode_state` (`6` row + `6` col + `2` mask bits), `14 -> 64 -> 64 -> 4` ReLU MLP with `Categorical(logits)`, scale-only return normalization $\tilde{G}_t = G_t/(\sigma_G + \epsilon)$, Adam (`lr=1e-3`), grad clipping (`max_norm=1.0`). |

---

## Experimental Results & Bonus Robustness

### 1. Canonical 6×6 Benchmark (`results/comparison_summary.csv`)

Trained across **5 independent seeds (`42..46`)** and evaluated greedily across **100 disjoint held-out episodes (`10000..10099`)**:

| Algorithm | Runs | Eval Mean Reward | Success Rate | Mean Steps | Collectibles | Collisions | Train Time (s) | Episodes $\to$ 90% Success |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Value Iteration** | `1` | **`11.00 ± 0.00`** | **`100%`** | `12.0` | `1.00` | `0.00` | **`0.0055 s`** *(19 iters)* | `n/a` *(DP)* |
| **Tabular Q-Learning** | `5` | **`11.00 ± 0.00`** | **`100% ± 0%`** | `12.0 ± 0.0` | `1.00 ± 0.00` | `0.00` | `0.637 ± 0.009 s` | `267 ± 22` |
| **REINFORCE** | `5` | `9.48 ± 0.85` | **`100% ± 0%`** | **`10.4 ± 0.9`** | `0.20 ± 0.45` | `0.00` | `33.017 ± 7.078 s` | **`218 ± 25`** |

### 2. Bonus Study: Unfamiliar Environment Changes (`results/bonus_robustness_summary.csv`)

| Variant | VI (Re-planned on Variant $P$) | VI (Frozen) | Q-Learning (Frozen, 5 Seeds) | REINFORCE (Frozen, 5 Seeds) |
| :--- | :---: | :---: | :---: | :---: |
| **Canonical Map** | `100.0%` (`+11.00`) | `100.0%` (`+11.00`) | `100.0%` (`+11.00`) | `100.0%` (`+9.48`) |
| **Slippery 10%** | `100.0%` (`+10.60`) | `100.0%` (`+10.62`) | `100.0%` (`+10.60`) | `98.0%` (`+7.78`) |
| **Slippery 20%** | `100.0%` (`+10.21`) | `100.0%` (`+10.23`) | `100.0%` (`+10.21`) | `97.4%` (`+7.27`) |
| **Random Start** | `100.0%` (`+11.14`) | `100.0%` (`+11.14`) | `61.2%` (`+3.32`) | `58.8%` (`-6.49`) |
| **Blocked `(4,2)`** | **`100.0%` (`+11.70`, 2 collectibles)** | `0.0%` (`-25.10`) | `0.0%` (`-25.10`) | **`40.0%`** (`-12.58`) |

---

## Repository Directory Structure

```text
GridIsExist/
├── README.md                              # Complete project overview, installation & usage guide
├── PROJECT_PLAN.md                        # Engineering blueprint & milestone roadmap
├── pyproject.toml                         # Pytest configuration & Python path setup
├── requirements.txt                       # Required Python dependencies
├── docs/
│   ├── mdp_spec.md                        # Formal MDP specification, diagrams & pseudocode
│   ├── CONTRIBUTION_LOG.md                # 5-member team contribution log & verification matrix
│   └── presentation_slides.pdf            # Final 12-slide widescreen 16:9 presentation PDF
├── report/
│   ├── AIE322_Report.md                   # Complete 7-section final written report (Markdown)
│   └── AIE322_Report.pdf                  # Final rendered academic report (PDF)
├── presentation/
│   ├── presentation_slides.md             # Slide deck outline & presenter notes
│   └── presentation_slides.pdf            # Mirror copy of the 12-slide presentation PDF
├── src/
│   ├── env/
│   │   ├── gridworld.py                   # Canonical 6x6 GridworldEnv, RewardConfig & P[s][a]
│   │   └── variants.py                    # Bonus unfamiliar variants (slip, random start, blocked)
│   ├── agents/
│   │   ├── value_iteration.py             # Synchronous Value Iteration (NumPy)
│   │   ├── q_learning.py                  # Model-free Tabular Q-Learning (NumPy)
│   │   └── reinforce.py                   # Model-free Monte Carlo REINFORCE (PyTorch)
│   ├── utils/seeding.py                   # Global seeding (random / NumPy / PyTorch) & disjoint check
│   ├── eval/
│   │   ├── evaluate.py                    # Unified greedy held-out evaluation interface
│   │   └── metrics.py                     # Episode summaries, rolling curves, CSV IO & aggregation
│   ├── viz/plots.py                       # 300-DPI Matplotlib figure suite (9 figures)
│   └── gui/
│       ├── app.py                         # Interactive 3-tab Pygame RL Studio application
│       └── theme.py                       # Modern dark-slate UI palette & vector chart primitives
├── scripts/
│   ├── run_gui.py                         # Launch the interactive Pygame RL Studio
│   ├── run_experiments.py                 # Full 5-seed training, evaluation, plotting & verification
│   ├── run_bonus_robustness.py            # Unfamiliar variants robustness benchmark & plot
│   └── build_pdfs.py                      # Automated PDF builder for report & presentation slides
├── tests/
│   ├── test_env.py                        # 31 unit tests for GridworldEnv & P[s][a]
│   ├── test_value_iteration.py            # 7 unit tests for ValueIterationAgent
│   ├── test_q_learning.py                 # 11 unit tests for QLearningAgent
│   ├── test_reinforce.py                  # 15 unit tests for REINFORCEAgent
│   └── test_integration.py                # 4 end-to-end integration, variant & headless Pygame GUI tests
└── results/
    ├── config.json                        # Recorded experiment config, seeds & library versions
    ├── training_curves.json               # Full per-seed training histories & VI residuals
    ├── policies.json                      # Extracted greedy policies across algorithms & seeds
    ├── eval_per_seed.csv                  # Raw per-seed held-out evaluation results
    ├── comparison_summary.csv             # Aggregated comparison table (mean ± std across seeds)
    ├── bonus_robustness_per_seed.csv      # Raw bonus robustness evaluation across 5 variants
    ├── bonus_robustness_summary.csv       # Aggregated bonus robustness table
    ├── experiment_summary.md              # Auto-generated markdown summary table
    ├── checkpoints/                       # Saved VI (.npz), 5 Q-tables (.npz) & 5 REINFORCE (.pt) models
    └── figures/                           # All 300-DPI benchmark plots + GUI preview screenshot
```

---

## Installation & Dependencies

### Prerequisites
- Python **3.10+**
- Dependencies listed in [`requirements.txt`](requirements.txt): `numpy>=1.24.0`, `torch>=2.0.0`, `matplotlib>=3.7.0`, `seaborn>=0.12.0`, `pygame>=2.5.0`, `markdown>=3.5.0`, `pytest>=7.4.0`.

```bash
# 1. Clone the repository
git clone https://github.com/MElnaggaro/GridIsExist.git
cd GridIsExist

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 3. Install all required packages
pip install -r requirements.txt
```

---

## Running Each Algorithm, Pipeline & PDFs

### 1. Launch the Interactive Pygame GUI Studio
```bash
python scripts/run_gui.py
```

### 2. Run Each RL Algorithm Independently from the CLI
```bash
# Model-based Value Iteration
python -m src.agents.value_iteration --gamma 0.99 --theta 1e-6 --max-steps 60 --output-dir results

# Model-free Tabular Q-Learning
python -m src.agents.q_learning --episodes 3000 --alpha 0.1 --gamma 0.99 --eps-decay 0.998 --seed 42

# Model-free PyTorch REINFORCE
python -m src.agents.reinforce --episodes 3000 --lr 1e-3 --gamma 0.99 --seed 42
```

### 3. Reproduce the Full Multi-Seed Benchmark & Visualizations
```bash
# Full canonical benchmark (~3 min: VI + 5-seed Q-Learning + 5-seed REINFORCE, 100 eval eps each, 300-DPI plots + verification)
python scripts/run_experiments.py

# Fast smoke-test run
python scripts/run_experiments.py --quick

# Rebuild all 300-DPI figures and verify CSV consistency from existing results/
python scripts/run_experiments.py --plots-only

# Reproduce the Bonus Robustness benchmark across all 5 unfamiliar variants
python scripts/run_bonus_robustness.py
```

### 4. Rebuild Final Report & Presentation Slide PDFs
```bash
python scripts/build_pdfs.py
```

---

## Running Tests

Execute the complete 68-test verification suite from the project root:

```bash
pytest
```

Verified suite breakdown (**`68 passed`**):
- `tests/test_env.py` — **31** environment, reward, truncation, connectivity & `P[s][a]` tests
- `tests/test_value_iteration.py` — **7** Bellman backup, toy MDP hand-check & checkpoint tests
- `tests/test_q_learning.py` — **11** TD target, `_NoPEnv` model-free guard, tie-breaking & convergence tests
- `tests/test_reinforce.py` — **15** 14-dim state encoding, return math, normalization, grad clipping & convergence tests
- `tests/test_integration.py` — **4** cross-agent contract, saved artifact loading, unfamiliar variants & headless Pygame GUI tests

---

## Submission Deliverables & Documentation

- **Final Written Report (Markdown & PDF):** [`report/AIE322_Report.md`](report/AIE322_Report.md) · [`report/AIE322_Report.pdf`](report/AIE322_Report.pdf)
- **Presentation Slides (12 Widescreen Slides PDF & Outline):** [`docs/presentation_slides.pdf`](docs/presentation_slides.pdf) · [`presentation/presentation_slides.md`](presentation/presentation_slides.md)
- **Team Contribution Log (5 Members):** [`docs/CONTRIBUTION_LOG.md`](docs/CONTRIBUTION_LOG.md)
- **Formal MDP Specification:** [`docs/mdp_spec.md`](docs/mdp_spec.md)
