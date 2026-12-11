# GridIsExist — AIE322 Final Presentation Slide Deck Outline

PDF Deck Location: [`docs/presentation_slides.pdf`](../docs/presentation_slides.pdf) (also mirrored at `presentation/presentation_slides.pdf`), generated automatically by `python scripts/build_pdfs.py`.

**Team:** **Mohammed Ayman** (`23101455`) & **Jana Hegazy** (`23101377`)

---

## Slide-by-Slide Summary (13 Widescreen 16:9 Slides)

1. **Title Slide:** *GridIsExist: Custom 6×6 Gridworld MDP, Comparative RL Benchmark & Held-Out Robustness* — Alamein International University, AIE322, **Mohammed Ayman (`23101455`)** & **Jana Hegazy (`23101377`)**.
2. **Problem Statement & Objectives:** Model-based DP vs. model-free TD vs. Policy Gradient; shared environment fairness; Official Section 6 Bonus Robustness; Native Pygame RL Studio.
3. **The 6×6 Gridworld Game & Native Pygame Studio:** Canonical layout, corridor trade-offs (`+9.10` vs. `+11.00` vs. `+11.90`), and screenshot of `GridIsExist Studio`.
4. **Formal MDP Formulation:** `(row, col, collected_mask)` 144-state bijective encoding preserving the Markov property, 4 actions, mutually exclusive rewards, `terminated` vs. `truncated` (`H = 60`, $\gamma = 0.99$).
5. **Software Architecture & Verification:** Decoupled packages (`src/env`, `src/agents`, `src/eval`, `src/viz`, `src/gui`), **71 passing `pytest` tests**, strict `env.P` vs. `reset()/step()` isolation.
6. **Method 1 — Synchronous Value Iteration (DP):** Bellman optimality equation, `19`-iteration convergence (`5.45 ms`, residual `0.0`), $V^*(s)$ heatmap.
7. **Method 2 — Tabular Q-Learning (TD):** Off-policy TD(0) update, `_NoPEnv` guard, random tie-breaking, `5/5` seeds at exact `+11.00` global optimum in `0.64 s`.
8. **Method 3 — PyTorch REINFORCE (Policy Gradient):** `14 -> 64 -> 64 -> 4` MLP, gradient clipping, and the **scale-only return normalization discovery** fixing greedy `argmax` cycles.
9. **Experimental Setup & Learning Dynamics:** Global seeding, disjoint seeds (`Train: 42..46`, `Eval: 10000..10099`, `Bonus: 20000..20099`), honest inter-seed variance reporting, rolling success curves.
10. **Canonical Quantitative Comparison:** Exact table from `results/comparison_summary.csv` + `algorithm_comparison.png`.
11. **Bonus Challenge (§6) — Strictly Frozen Robustness Across 3 Single-Factor Variants:** `V1: Start Dist`, `V2: Slip 20%`, `V3: Reward Shift (C=0)` across `5 seeds × 100 eps = 500 eps/cond` (`bonus_robustness_comparison.png`), highlighting **ranking inversion on V3 (`REINFORCE #1`)**.
12. **Bonus Delta Analysis ($\Delta$) & Concrete Failure Cases:** `bonus_robustness_deltas.png` + exact logged failure traces `FC-1` (`(3,5)` Q-Learning oscillation), `FC-2` (`45`-collision REINFORCE slip trap), `FC-3` (`60`-collision `(3,5)` wall loop), and `FC-4` (`C0` detour cost under `C=0`).
13. **Conclusions, Team Contributions & Live Pygame Demo:** Key takeaways, Mohammed Ayman (`23101455`) & Jana Hegazy (`23101377`) contribution map, and `python scripts/run_gui.py` live demonstration guide.
