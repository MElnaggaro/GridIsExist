# GridIsExist — Custom 6×6 Gridworld & From-Scratch Reinforcement Learning

[![Course](https://img.shields.io/badge/Course-AIE322%20Advanced%20ML-0A66C2)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](#)
[![MDP](https://img.shields.io/badge/MDP-6x6%20%7C%20144%20States%20%7C%204%20Actions-2EA44F)](#environment-specification)
[![Tests](https://img.shields.io/badge/Tests-38%20Passing-success)](#running-tests)

**GridIsExist** is a custom deterministic **6×6 Gridworld** Markov Decision Process (MDP) environment and Reinforcement Learning benchmark built **from scratch** for the **AIE322 Advanced Machine Learning** project. It provides a unified environment supporting both **model-based planning** (`P[s][a]`) and **model-free interaction** (`reset()` / `step()`) to evaluate three core RL paradigms side-by-side:

1. **Dynamic Programming:** Value Iteration *(NumPy, model-based)* — **Implemented**
2. **Temporal-Difference Learning:** Tabular Q-Learning *(NumPy, model-free)* — *Planned*
3. **Policy-Based Learning:** REINFORCE *(PyTorch Policy Gradient, model-free)* — *Planned*

---

## Table of Contents

- [Environment Specification](#environment-specification)
- [Implemented Baseline Results](#implemented-baseline-results)
- [Repository Structure](#repository-structure)
- [Quickstart & Installation](#quickstart--installation)
- [Usage Examples](#usage-examples)
- [Running Tests](#running-tests)
- [Documentation](#documentation)

---

## Environment Specification

### Canonical 6×6 Grid Layout

Coordinates are zero-indexed `(row, col)` with `9` fixed impassable obstacles (`X`), `2` single-use collectibles (`C0`, `C1`), start `S`, and goal `G`:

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

### Formal MDP Summary

| Component | Specification |
| :--- | :--- |
| **State Space (`S`)** | `(row, col, collected_mask)` with 2-bit mask `00, 01, 10, 11` → **`144` states** (`104` reachable) |
| **State Encoding** | `state_id = (row * 6 + col) * 4 + collected_mask` (`0..143`) |
| **Action Space (`A`)** | `0: LEFT (0, -1)` · `1: DOWN (+1, 0)` · `2: RIGHT (0, +1)` · `3: UP (-1, 0)` |
| **Transition Model (`P`)** | Deterministic `P[state][action] = [(1.0, next_state, reward, is_terminal)]` |
| **Reward System** | Goal `(5, 5)`: **`+10.0`** · First-time `C0`/`C1`: **`+2.0`** · Normal step: **`-0.1`** · Collision: **`-0.5`** |
| **Episode Horizon** | `max_steps = 60` (`terminated=True` at Goal; `truncated=True` at step limit) |

> [!NOTE]
> Embedding the 2-bit `collected_mask` inside the state ensures single-use collectible rewards remain strictly **Markovian**. Full mathematical details, state-transition diagrams, and flowcharts are documented in [docs/mdp_spec.md](docs/mdp_spec.md).

---

## Implemented Baseline Results

| Algorithm | Paradigm | Status | Iterations / Training | `V*(start)` | Eval Reward | Steps | Collectibles | Goal Reached |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Value Iteration** | Model-Based DP | **Done** | `19` iters (`delta=0.0`, `γ=0.99`, `θ=1e-6`) | `9.9240` | **`11.00`** | `12` | `1` (`C0`) | `True` |
| **Tabular Q-Learning** | Model-Free TD | Planned | — | — | — | — | — | — |
| **REINFORCE** | Policy Gradient | Planned | — | — | — | — | — | — |

*Note: Under `γ = 0.99`, collecting `C0` and proceeding directly to `G` in 12 steps yields a higher discounted return (`9.9240`) than detouring 12 extra steps to `C1`, because discounting `+10.0` across 24 steps outweighs `C1`'s `+2.0` bonus.*

---

## Repository Structure

```text
advanced-ML/
├── README.md                           # Project overview, usage & verified results
├── PROJECT_PLAN.md                     # Technical blueprint, issue specs & milestones
├── pyproject.toml                      # Project metadata & pytest configuration
├── requirements.txt                    # Python dependencies
├── .gitignore
├── docs/
│   ├── mdp_spec.md                     # Formal MDP spec, Mermaid diagrams & pseudocode
│   └── contribution_log.md             # Milestone & deliverable tracking log
├── src/
│   ├── __init__.py
│   ├── env/
│   │   ├── __init__.py
│   │   └── gridworld.py                # GridworldEnv, RewardConfig & P[s][a] builder
│   ├── agents/
│   │   ├── __init__.py
│   │   └── value_iteration.py          # ValueIterationAgent & standalone CLI runner
│   ├── evaluation/
│   │   └── __init__.py                 # Shared evaluation & plotting utilities (upcoming)
│   └── experiments/
│       └── __init__.py                 # Multi-seed experiment runner (upcoming)
├── tests/
│   ├── test_env.py                     # 31 unit tests for GridworldEnv & P[s][a]
│   └── test_value_iteration.py         # 7 unit tests for ValueIterationAgent
├── results/
│   ├── value_iteration_model.npz       # Converged V*, Q*, policy* & deltas
│   ├── value_iteration_summary.json    # Rollout trajectory & metrics JSON
│   └── figures/                        # Saved plots & heatmaps
├── report/                             # Final technical report deliverables
└── presentation/                       # Presentation slides & demo materials
```

---

## Quickstart & Installation

```bash
# 1. Clone the repository
git clone https://github.com/MElnaggaro/GridIsExist.git
cd GridIsExist

# 2. (Recommended) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage Examples

### 1. Interact with `GridworldEnv` (Model-Free & Model-Based)

```python
from src.env.gridworld import DOWN, RIGHT, GridworldEnv

env = GridworldEnv(max_steps=60)
state, info = env.reset(seed=42)

print(env.render(mode="ansi"))
print("Transitions from state 0, action RIGHT:", env.P[0][RIGHT])

next_state, reward, terminated, truncated, info = env.step(DOWN)
print(f"next_state={next_state}, decoded={env.decode_state(next_state)}, reward={reward}")
```

### 2. Run Value Iteration from the CLI

```bash
python3 -m src.agents.value_iteration --gamma 0.99 --theta 1e-6 --max-steps 60 --output-dir results
```

Outputs generated:
- `results/value_iteration_model.npz` — serialized `V`, `Q`, `policy`, `deltas`, and hyperparameters.
- `results/value_iteration_summary.json` — convergence metrics and full greedy rollout trajectory.

### 3. Load a Saved Value Iteration Policy in Python

```python
from src.agents.value_iteration import ValueIterationAgent
from src.env.gridworld import GridworldEnv

env = GridworldEnv()
agent = ValueIterationAgent().load("results/value_iteration_model.npz")

state, _ = env.reset()
done = False
while not done:
    action = agent.select_action(state)
    state, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

---

## Running Tests

Run the full test suite from the repository root (`pyproject.toml` configures `pythonpath` and verbose output automatically):

```bash
python3 -m pytest
```

Current verified test status: **`38 passed`** (`31` environment & `P[s][a]` tests in `tests/test_env.py`, `7` Value Iteration tests in `tests/test_value_iteration.py`).

---

## Documentation

- **Formal MDP Specification & Diagrams:** [docs/mdp_spec.md](docs/mdp_spec.md)
- **Project Blueprint & Issue Roadmap:** [PROJECT_PLAN.md](PROJECT_PLAN.md)
- **Contribution & Milestone Log:** [docs/contribution_log.md](docs/contribution_log.md)
