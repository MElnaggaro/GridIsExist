# GridIsExist — AIE322 Final Presentation Slide Deck Outline

PDF Deck Location: [`docs/presentation_slides.pdf`](../docs/presentation_slides.pdf) (also mirrored at `presentation/presentation_slides.pdf`), generated automatically by `python scripts/build_pdfs.py`.

---

## Slide-by-Slide Summary (12 Widescreen 16:9 Slides)

1. **Title Slide:** *GridIsExist: Custom 6×6 Gridworld MDP & Comparative RL Benchmark* — Alamein International University, AIE322 Advanced Machine Learning, 5-member team overview.
2. **Problem Statement & Objectives:** Model-based planning vs. model-free TD vs. model-free Policy Gradient; shared environment fairness; bonus robustness & native Pygame RL Studio.
3. **The 6×6 Gridworld Game & Interactive Pygame Studio:** Canonical layout (`S`, `G`, 9 obstacles `X`, 2 single-use collectibles `C0`, `C1`), corridor trade-offs (`+9.10` vs. `+11.00` vs. `+11.90`), and screenshot of `GridIsExist Studio`.
4. **Formal MDP Formulation:** State tuple `(row, col, collected_mask)` (`144` states, `104` reachable) preserving the Markov property, 4 actions, mutually exclusive rewards (`+10`, `+2`, `-0.1`, `-0.5`), `terminated` vs. `truncated` (`H = 60`, $\gamma = 0.99$).
5. **Implementation Architecture & Paradigm Comparison:** Modular Python packages (`src/env`, `src/agents`, `src/eval`, `src/viz`, `src/gui`), **68 passing `pytest` tests**, strict separation of `env.P` (DP only) vs. `reset()/step()` (Q-Learning & REINFORCE).
6. **Algorithm 1 — Synchronous Value Iteration (Dynamic Programming):** Bellman optimality equation, terminal non-bootstrapping, `19`-iteration convergence (`5.45 ms`, residual `0.0`), $V^*(s)$ heatmap and optimal 4-mask policy plots.
7. **Algorithm 2 — Tabular Q-Learning (Model-Free TD):** TD(0) update rule, `_NoPEnv` guard, uniform random tie-breaking, exponential $\varepsilon$-decay (`1.0 -> 0.05`), 5-seed reward learning curve (`11.00 ± 0.00`).
8. **Algorithm 3 — Monte Carlo REINFORCE (PyTorch Policy Gradient):** 14-dim `encode_state` vector, `14 -> 64 -> 64 -> 4` Categorical MLP, gradient clipping (`1.0`), and the **scale-only return normalization discovery** fixing deterministic `argmax` cycles.
9. **Experimental Setup & Reproducibility Protocol:** Global seeding (`random`, NumPy, PyTorch), 5 training seeds (`42..46`) strictly disjoint from 100 held-out evaluation seeds (`10000..10099`), deterministic env variance note.
10. **Results & Comparative Analysis:** Exact table from `results/comparison_summary.csv` + `algorithm_comparison.png` & `policy_comparison.png` (`VI` & `Q-Learning` `11.00`, `REINFORCE` `9.48 ± 0.85`, all `100%` goal success).
11. **Bonus Study — Unfamiliar Environment Changes:** Results on `slip_10`, `slip_20`, `random_start`, and `blocked_corridor (4,2)` (`bonus_robustness.png`) contrasting frozen policies against model-based DP re-planning (`+11.70`).
12. **Challenges, Limitations, Conclusions & Live Demo Guide:** Discounting math, off-path coverage limitations, team contribution summary, and 1-command Pygame Studio live demo (`python scripts/run_gui.py`).
