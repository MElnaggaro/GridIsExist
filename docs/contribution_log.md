# Team Contribution Log — AIE322 Reinforcement Learning Project

This log tracks completed project deliverables, tests, and evidence per module.

| Module / Milestone | Deliverable | Evidence / Verification | Status |
| :--- | :--- | :--- | :--- |
| **Environment & MDP Spec** | `src/env/gridworld.py`, `docs/mdp_spec.md`, `tests/test_env.py` | 144-state encoding, `P[s][a]` probability verification, 31 unit tests passing | Completed |
| **Dynamic Programming (Value Iteration)** | `src/agents/value_iteration.py`, `tests/test_value_iteration.py`, `results/value_iteration_model.npz`, `results/value_iteration_summary.json` | Converges in 19 iterations (`gamma=0.99`, `theta=1e-6`), 7 unit tests passing | Completed |
| **Project Scaffolding** | `pyproject.toml`, `requirements.txt`, `.gitignore`, `README.md`, package directories | Clean directory layout & `pytest` configuration verified | Completed |
| **Tabular Q-Learning** | `src/agents/q_learning.py`, `tests/test_q_learning.py` | — | Pending |
| **REINFORCE (Policy Gradient)** | `src/agents/reinforce.py`, `tests/test_reinforce.py` | — | Pending |
| **Evaluation & Figures** | `src/evaluation/`, `src/experiments/run_experiments.py`, `results/metrics.csv`, `results/metrics.json`, `results/figures/` | — | Pending |
| **Final Report & Presentation** | `report/report.md`, `report/report.pdf`, `presentation/` | — | Pending |
