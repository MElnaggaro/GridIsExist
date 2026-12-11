# Team Contribution Log — AIE322 Reinforcement Learning Project (`GridIsExist`)

**Institution:** Alamein International University — Faculty of Computer Science & Engineering  
**Course:** AIE322 — Advanced Machine Learning  
**Team Size:** 5 Members *(fill full student names and IDs in the table below before submission)*  

---

## 1. Per-Member Responsibilities, Deliverables, and Verification Evidence

| Member | Student Name & ID *(Fill In)* | Assigned Scope & Coordination Role | Code, Docs, Experiment & Report Artifacts | Verification Evidence |
| :--- | :--- | :--- | :--- | :--- |
| **Member 1** | `[Member 1 Full Name]`<br>`ID: [ID-1]` | **Environment & Formal MDP Specification (Issue #1):** Designed canonical 6×6 Gridworld map, `(row, col, collected_mask)` 144-state bijective encoding, mutually exclusive reward rules, deterministic `P[s][a]` builder, ASCII renderer, and BFS connectivity checks. | `src/env/gridworld.py`<br>`docs/mdp_spec.md`<br>`tests/test_env.py`<br>`report/AIE322_Report.md` (§§1–2) | **31/31** unit tests passing in `tests/test_env.py`; `verify_transition_model()` confirms $\sum p = 1.0$ across all 576 state-action pairs. |
| **Member 2** | `[Member 2 Full Name]`<br>`ID: [ID-2]` | **Model-Based Dynamic Programming (Issue #2):** Implemented synchronous Value Iteration from scratch in NumPy, terminal non-bootstrapping, greedy policy extraction, 20-repeat runtime benchmarking, and `.npz`/JSON checkpoint persistence. | `src/agents/value_iteration.py`<br>`tests/test_value_iteration.py`<br>`results/value_iteration.json`<br>`results/checkpoints/value_iteration.npz`<br>`report/AIE322_Report.md` (§3.1) | **7/7** unit tests passing in `tests/test_value_iteration.py`; converges in `19` iterations (`residual = 0.0`, `V*(0) = 9.9240`, `5.45 ms`). |
| **Member 3** | `[Member 3 Full Name]`<br>`ID: [ID-3]` | **Model-Free Tabular Q-Learning (Issue #4):** Implemented TD(0) Q-Learning using only `reset()`/`step()` (zero `env.P` access verified via `_NoPEnv`), uniform random greedy tie-breaking, terminal vs. truncated targets, configurable $\varepsilon$-decay, and `.npy`/`.npz` checkpointing. | `src/agents/q_learning.py`<br>`tests/test_q_learning.py`<br>`results/checkpoints/q_learning_seed42..46.npz`<br>`report/AIE322_Report.md` (§3.2) | **11/11** unit tests passing in `tests/test_q_learning.py`; achieves global optimum `11.00 ± 0.00` (`100%` success) across all 5 seeds. |
| **Member 4** | `[Member 4 Full Name]`<br>`ID: [ID-4]` | **Policy-Gradient REINFORCE (Issue #5):** Implemented 14-dim `encode_state` representation, PyTorch `PolicyNetwork` (`14 -> 64 -> 64 -> 4`), discounted MC returns, scale-only return normalization fix, gradient clipping (`max_norm = 1.0`), and `.pt` serialization. | `src/agents/reinforce.py`<br>`tests/test_reinforce.py`<br>`results/checkpoints/reinforce_seed42..46.pt`<br>`report/AIE322_Report.md` (§§3.3, 6.2) | **15/15** unit tests passing in `tests/test_reinforce.py`; achieves `100%` goal-reaching success (`9.48 ± 0.85`) across all 5 seeds. |
| **Member 5** | `[Member 5 Full Name]`<br>`ID: [ID-5]` | **Evaluation Pipeline, Bonus Variants, Pygame Studio & Final Integration (Issues #6 & #7):** Implemented global seeding, held-out evaluator (`10000..10099`), 300-DPI figure suite, unfamiliar environment variants benchmark, native Pygame GUI Studio, final report PDF, and presentation slides. | `src/utils/seeding.py`, `src/eval/`, `src/viz/plots.py`<br>`src/env/variants.py`, `src/gui/`<br>`scripts/run_experiments.py`, `scripts/run_bonus_robustness.py`, `scripts/run_gui.py`, `scripts/build_pdfs.py`<br>`tests/test_integration.py`<br>`report/AIE322_Report.pdf`, `docs/presentation_slides.pdf` | **4/4** end-to-end integration & headless Pygame GUI tests passing (**68/68** total suite); `verify_outputs()` passes all integrity checks. |

---

## 2. Milestone & Deliverable Completion Checklist

| Issue / Milestone | Primary Deliverables | Verification Command / Artifact | Status |
| :--- | :--- | :--- | :---: |
| **Issue #1 — Gridworld Environment** | `src/env/gridworld.py`, `docs/mdp_spec.md`, `tests/test_env.py` | `pytest tests/test_env.py` (`31 passed`) | Completed |
| **Issue #2 — Value Iteration (DP)** | `src/agents/value_iteration.py`, `tests/test_value_iteration.py` | `pytest tests/test_value_iteration.py` (`7 passed`) | Completed |
| **Issue #4 — Tabular Q-Learning** | `src/agents/q_learning.py`, `tests/test_q_learning.py`, `results/checkpoints/q_learning_seed*.npz` | `pytest tests/test_q_learning.py` (`11 passed`) | Completed |
| **Issue #5 — REINFORCE (PyTorch)** | `src/agents/reinforce.py`, `tests/test_reinforce.py`, `results/checkpoints/reinforce_seed*.pt` | `pytest tests/test_reinforce.py` (`15 passed`) | Completed |
| **Issue #6 — Multi-Seed Evaluation & Plots** | `src/utils/seeding.py`, `src/eval/`, `src/viz/plots.py`, `scripts/run_experiments.py`, `results/*.csv`, `results/figures/*.png` | `python scripts/run_experiments.py --plots-only` (`Verification passed`) | Completed |
| **Bonus — Unfamiliar Game Variants** | `src/env/variants.py`, `scripts/run_bonus_robustness.py`, `results/bonus_robustness_*.csv`, `results/figures/bonus_robustness.png` | `python scripts/run_bonus_robustness.py` | Completed |
| **Interactive Pygame RL Studio** | `src/gui/app.py`, `src/gui/theme.py`, `scripts/run_gui.py`, `results/figures/gui_studio_preview.png` | `python scripts/run_gui.py` / `pytest tests/test_integration.py` | Completed |
| **Issue #7 — Integration, Report & Slides** | `README.md`, `report/AIE322_Report.md`, `report/AIE322_Report.pdf`, `docs/CONTRIBUTION_LOG.md`, `docs/presentation_slides.pdf` | `pytest` (`68 passed`) & `python scripts/build_pdfs.py` | Completed |

---

## 3. Defense & Individual Questioning Readiness Matrix

In compliance with Requirement 5.3 of the official AIE322 rubric, every team member is prepared to explain both the overall end-to-end system and their individual technical domain:
- **Overall System Mastery (All 5 Members):** Why `collected_mask` is required for the Markov property (`144` states), difference between `terminated` and `truncated` (`max_steps = 60`), why $\gamma = 0.99$ prefers `S -> C0 -> G` (`+11.00`, 12 steps) over the 24-step `C1` detour, and live walkthrough of the Pygame RL Studio (`python -m src.gui`).
- **Git & Experimental Provenance:** All CSV tables (`results/eval_per_seed.csv`, `results/comparison_summary.csv`, `results/bonus_robustness_summary.csv`) and 300-DPI figures (`results/figures/`) are deterministically generated from `scripts/run_experiments.py` and `scripts/run_bonus_robustness.py` under recorded configuration `results/config.json`.
