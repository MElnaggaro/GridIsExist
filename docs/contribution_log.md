# Team Contribution Log — AIE322 Reinforcement Learning Project (`GridIsExist`)

**Institution:** Alamein International University — Faculty of Computer Science & Engineering  
**Course:** AIE322 — Advanced Machine Learning  
**Team Members:** **Mohammed Ayman** (`23101455`) & **Jana Hegazy** (`23101377`)  

---

## 1. Per-Member Responsibilities, Deliverables, and Verification Evidence

| Team Member | Student ID | Assigned Scope & GitHub Issues | Concrete Code, Experiment, Figure & Report Artifacts | Verification Evidence |
| :--- | :---: | :--- | :--- | :--- |
| **Mohammed Ayman** | `23101455` | **Issue #1** (Gridworld Environment & Formal MDP)<br>**Issue #2** (Dynamic Programming — Value Iteration)<br>**Issue #8** (Section 6 Bonus Robustness Challenge)<br>**Issue #7** (Pygame RL Studio, Integration, Final Report & Slides) | • `src/env/gridworld.py`, `docs/mdp_spec.md`, `tests/test_env.py`<br>• `src/agents/value_iteration.py`, `tests/test_value_iteration.py`, `results/value_iteration_model.npz`<br>• `src/env/variants.py`, `scripts/run_bonus_robustness.py`, `tests/test_bonus_variants.py`, `results/bonus_config.json`, `results/bonus_robustness_*.csv`, `results/bonus_failure_cases.json`<br>• `src/gui/app.py`, `src/gui/theme.py`, `scripts/run_gui.py`, `tests/test_integration.py`<br>• `README.md`, `report/AIE322_Report.md/.pdf`, `docs/presentation_slides.pdf`, `docs/CONTRIBUTION_LOG.md`, `scripts/build_pdfs.py` | • **31/31** env tests & `verify_transition_model()` pass<br>• **7/7** VI tests pass (`19` iters, `5.45 ms`, `V*(0) = 9.9240`)<br>• **2/2** bonus isolation & frozen-immutability tests pass (`6,000` frozen eval episodes, 4 logged failure cases)<br>• **5/5** integration & exhaustive Pygame GUI stress tests pass<br>• Git commits: `02e2e7f` .. `aef21a6` & final submission |
| **Jana Hegazy** | `23101377` | **Issue #4** (Tabular Q-Learning from Scratch)<br>**Issue #5** (PyTorch REINFORCE Policy Gradient)<br>**Issue #6** (Unified 5-Seed Training, Held-Out Evaluation & 300-DPI Visualization Pipeline) | • `src/agents/q_learning.py`, `tests/test_q_learning.py`, `results/checkpoints/q_learning_seed42..46.npz`<br>• `src/agents/reinforce.py`, `tests/test_reinforce.py`, `results/checkpoints/reinforce_seed42..46.pt`<br>• `src/utils/seeding.py`, `src/eval/evaluate.py`, `src/eval/metrics.py`, `src/viz/plots.py`, `scripts/run_experiments.py`<br>• `results/config.json`, `results/training_curves.json`, `results/eval_per_seed.csv`, `results/comparison_summary.csv`, `results/figures/*.png`<br>• Report §§3.2–3.3, §§5–6 analysis & peer verification | • **11/11** Q-Learning tests pass (`_NoPEnv` zero-model guard; `11.00 ± 0.00` on 5/5 seeds)<br>• **15/15** REINFORCE tests pass (`100%` goal success across 5/5 seeds; scale-only normalization fix)<br>• `verify_outputs()` confirms disjoint seeds, row counts, CSV aggregation parity & all figures<br>• Git commits: `4fd0e80`, `9d54d82`, `1c30cbc` (PR #10) |

---

## 2. Milestone & Deliverable Verification Matrix

| Milestone / Issue | Owner | Key Deliverables | Verification Command & Observed Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Issue #1 — Gridworld Env** | Mohammed Ayman (`23101455`) | `src/env/gridworld.py`, `docs/mdp_spec.md`, `tests/test_env.py` | `pytest tests/test_env.py` → **`31 passed`** | Completed |
| **Issue #2 — Value Iteration** | Mohammed Ayman (`23101455`) | `src/agents/value_iteration.py`, `tests/test_value_iteration.py` | `pytest tests/test_value_iteration.py` → **`7 passed`** | Completed |
| **Issue #4 — Tabular Q-Learning** | Jana Hegazy (`23101377`) | `src/agents/q_learning.py`, `tests/test_q_learning.py`, 5 `.npz` checkpoints | `pytest tests/test_q_learning.py` → **`11 passed`** | Completed |
| **Issue #5 — REINFORCE (PyTorch)** | Jana Hegazy (`23101377`) | `src/agents/reinforce.py`, `tests/test_reinforce.py`, 5 `.pt` checkpoints | `pytest tests/test_reinforce.py` → **`15 passed`** | Completed |
| **Issue #6 — Eval & 300-DPI Plots** | Jana Hegazy (`23101377`) | `src/utils/seeding.py`, `src/eval/`, `src/viz/plots.py`, `scripts/run_experiments.py`, `results/*.csv` | `python scripts/run_experiments.py --plots-only` → **`Verification passed`** | Completed |
| **Issue #8 — Bonus Robustness (§6)** | Mohammed Ayman (`23101455`) | `src/env/variants.py`, `scripts/run_bonus_robustness.py`, `tests/test_bonus_variants.py`, `results/bonus_*.{json,csv}`, 2 bonus figures | `python scripts/run_bonus_robustness.py` & `pytest tests/test_bonus_variants.py` → **`2 passed`**, frozen check OK | Completed |
| **Pygame RL Studio (GUI)** | Mohammed Ayman (`23101455`) | `src/gui/app.py`, `src/gui/theme.py`, `scripts/run_gui.py`, `tests/test_integration.py` | `pytest tests/test_integration.py` → **`5 passed`** | Completed |
| **Issue #7 — Final Submission** | Mohammed Ayman (`23101455`) & Jana Hegazy (`23101377`) | `README.md`, `report/AIE322_Report.md/.pdf`, `docs/presentation_slides.pdf`, `docs/CONTRIBUTION_LOG.md` | `pytest` → **`71 passed`**; `python scripts/build_pdfs.py` OK | Completed |

---

## 3. Defense & Individual Questioning Readiness (Rubric §5.3 & Discussion — 3 Marks)

Both **Mohammed Ayman (`23101455`)** and **Jana Hegazy (`23101377`)** have jointly reviewed the complete codebase, experimental CSVs, and bonus robustness traces, and are prepared to answer individual questions on:
1. Why embedding the 2-bit `collected_mask` (`144` states) restores the Markov property for single-use collectibles.
2. Exact mathematical differences between Value Iteration (model-based synchronous backup), Q-Learning (model-free off-policy TD(0) with terminal vs. truncated bootstrapping), and REINFORCE (PyTorch neural Monte Carlo policy gradient).
3. Why $\gamma = 0.99$ makes `S -> C0 -> G` (`+11.00`, discounted `9.9240`) strictly superior to the 24-step `C0 + C1` detour (`+11.90`, discounted `9.5122`).
4. Why per-episode mean-centering broke deterministic `argmax` evaluation in REINFORCE and how scale-only normalization fixed it from `5/10` to `10/10` seeds.
5. Why **Frozen Value Iteration** dominates under `V1: Start Shift` (`100%` vs. `61%`/`60%`) and `V2: Slip 20%` (`+10.22`), why **method ranking inverts on `V3: Reward Shift (C=0)`** (`REINFORCE +9.08` beats `VI/Q-Learning +9.00`), and the exact state trajectories of failure cases `FC-1` through `FC-4`.
