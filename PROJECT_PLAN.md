# AIE322 Advanced Machine Learning Project — Integrated Technical Blueprint & GitHub Project Plan

---

## 1. Project Overview

This document is the authoritative, implementation-ready project plan for the **AIE322 Advanced Machine Learning** project: a custom **Gridworld Reinforcement Learning Environment** built from scratch in Python by a **two-student team**.

### Core Objective
Design, implement, evaluate, and compare **three from-scratch Reinforcement Learning paradigms** on one shared, deterministic 6×6 Gridworld environment featuring fixed obstacles, two single-use collectible rewards, and a terminal goal:
1. **Dynamic Programming:** **Value Iteration** (model-based planning via transition table `P`).
2. **Temporal-Difference Learning:** **Tabular Q-Learning** (model-free, off-policy value control).
3. **Policy-Based Learning:** **REINFORCE** (model-free Monte Carlo Policy Gradient with PyTorch).
4. **Optional Advanced Bonus Challenge (Up to +5 Points — Official Rubric §6):** Held-out robustness evaluation of the **frozen** trained policies across three controlled, single-factor unseen environment variants — **(i) Starting-State Distribution Shift**, **(ii) Stochastic Transition Dynamics**, and **(iii) Modified Reward Schedule** — with zero retraining, fine-tuning, or re-planning.

### Official Course Context & Policy Flags
- **Course Materials Verified:** Based on inspection of the 5 AIE322 lab notebooks (`Lab1_CartPole`, `Lab2-Atari-SpaceInvaders`, `Lab4_Frozen_Lake_as_a_Markov_Decision_Process`, `Lab5_-_Bellman_Equation`, `Lab6_-_DynamicProgramming`) and `Fall 2026 AIE322 Advanced Machine Learning Project.pdf`:
  - **Reusable Foundations:** Lab 4's `MarkovDecisionProcess` `P[s][a]` tuple format `(prob, next_state, reward, is_terminal)` and action encoding (`0: LEFT, 1: DOWN, 2: RIGHT, 3: UP`); Lab 5's Bellman backup loops; Lab 6's `sns.heatmap` visualization and `delta` convergence tracking; Lab 1/2's seeding and train-vs-test separation.
  - **Must Be Built From Scratch:** Neither Value Iteration, Tabular Q-Learning, nor REINFORCE exists in the supplied notebooks (Lab 1 uses supervised cloning on random CartPole games; Lab 2 uses `keras-rl2` DQN; Lab 6 stops at Policy Iteration). All three target algorithms are implemented from scratch without RL agent libraries.

> [!IMPORTANT]
> **Instructor Confirmation Required (From Official PDF):**
> 1. **Team Size Discrepancy:** `Fall 2026 AIE322 Advanced Machine Learning Project.pdf` (Pages 1 & 4) states *"Teams must contain five team members."* Confirm in writing with your instructor that your **2-student team** exception is approved.
> 2. **Deadline Typo:** Page 4 of the PDF lists `12-Dec-2025`—confirm the exact Fall 2026 submission date.

---

## 2. Inconsistencies & Reconciliation Log (Prior Plan vs. Six Agreed Issues)

Per project governance, all differences between the earlier draft plan in `PROJECT_PLAN.md` and the six agreed GitHub Issues are explicitly documented here rather than silently altered:

| Aspect | Earlier Draft Plan | Agreed Six GitHub Issues (Authoritative) | Resolution in This Updated Plan |
| :--- | :--- | :--- | :--- |
| **Issue Count & Ownership** | 17 issues across 5 milestones (`M1`–`M5`), with multiple issues assigned to `"Both"` | **6 issues (`#1`–`#6`)** across **3 milestones**, each with **one sole assignee** | Adopted the exact **6 issues**, **3 milestones**, and **sole-assignee rule**. |
| **Obstacle Count Typo** | Prose stated `8 impassable wall cells` while listing 9 coordinates | Explicitly states **9 obstacles** matching the canonical 6×6 map | Fixed to **9 obstacles**: `(0,3), (1,1), (1,3), (2,1), (3,2), (3,3), (4,3), (4,5), (5,1)`. |
| **Environment API Names** | `render(mode=...)` and `get_transition_model()` | `render()`, `encode_state(state)`, `decode_state(state_id)`, `build_transition_model()` | Adopted exact Issue #1 method signatures. |
| **REINFORCE Network Output** | `Linear(64, 4) -> Softmax` | `Linear(4) -> Action Logits` passed to `Categorical(logits=...)` | Adopted **logits + `Categorical`** (more numerically stable). |
| **Evaluation & Results Paths** | `src/eval/`, `scripts/run_experiments.py`, `results/comparison_summary.csv` | `src/evaluation/`, `src/experiments/run_experiments.py`, `results/metrics.csv`, `results/metrics.json`, `results/figures/` | Adopted exact Issue #6 paths. |
| **Visualization Ownership** | Split between Member 1 (`renderer.py`, heatmaps) & Member 2 (curves) | **Solely Member 2** under Issue #6 (all curves, heatmaps, policy arrows, comparative plots) | Assigned all evaluation and plotting deliverables to **Member 2** (Issue #6). |
| **Documentation Paths** | `report/AIE322_Report.md/.pdf`, `docs/CONTRIBUTION_LOG.md`, `docs/presentation_slides.pdf` | `report/report.md`, `report/report.pdf`, `presentation/`, `docs/contribution_log.md` | Adopted exact Issue #3 paths. |
| **Report Section Structure** | Used PDF Page 3's 7 titles (combining eval+results in §5, conclusion+references in §6, contribution table in §7) | Issue #3 specifies: 1. Intro & Problem Def, 2. Env & MDP, 3. Algorithms & Math, 4. Implementation Details, 5. Experimental Setup & Eval Metrics, 6. Results & Comparative Analysis, 7. Conclusion & Future Work | Retained Issue #3's exact 7 sections **and** flagged that §7 + `docs/contribution_log.md` must also include **Limitations, References, and the Team Contribution Table** to satisfy the official PDF rubric (Page 3). |
| **Reward Overlap Convention** | Clarified `+1.9` (`+2.0 - 0.1`) on collectible and `+10.0` flat on goal | Lists Goal `+10`, Collectible `+2`, Normal `-0.1`, Collision `-0.5` | Kept Issue #1 values and flagged as a Day-1 spec item in `docs/mdp_spec.md` whether `+10`/`+2` replace `-0.1` or add to `-0.1`. |
| **Deterministic Eval Note** | Treated 100 eval episodes generically | Explicitly warns not to present identical deterministic rollouts as independent samples; report variance across training seeds | Integrated Issue #6's statistical note directly into §6 and §9. |

---

## 3. Team Structure and Ownership

The team consists of **exactly two members**. Every GitHub Issue has **one sole assignee** (zero shared issue ownership):

| Team Member | Solely Assigned Issues | Owned Components & Deliverables |
| :--- | :--- | :--- |
| **Member 1** | **Issue #1** (`[Environment]`), **Issue #2** (`[Dynamic Programming]`), **Issue #3** (`[Integration]`) | `src/env/gridworld.py`, `tests/test_env.py`, `docs/mdp_spec.md`, `src/agents/value_iteration.py`, `tests/test_value_iteration.py`, `README.md`, `report/report.md`, `report/report.pdf`, `presentation/`, `docs/contribution_log.md` |
| **Member 2** | **Issue #4** (`[Q-Learning]`), **Issue #5** (`[REINFORCE]`), **Issue #6** (`[Evaluation]`) | `src/agents/q_learning.py`, `tests/test_q_learning.py`, `src/agents/reinforce.py`, `tests/test_reinforce.py`, `src/evaluation/`, `src/experiments/run_experiments.py`, `results/metrics.csv`, `results/metrics.json`, `results/figures/` |

> [!NOTE]
> Even though each issue has a single sole assignee responsible for delivery, **both students must understand all components** for individual questioning during the final defense (PDF Rubric Section 5.3 & Discussion).

### Target Repository Layout
```text
advanced-ML/
├── README.md                           # Execution instructions & repo guide (Issue #3 - M1)
├── requirements.txt                    # numpy, torch, matplotlib, seaborn, pytest (Issue #3 - M1)
├── docs/
│   ├── mdp_spec.md                     # Formal MDP spec, diagrams & flowchart (Issue #1 - M1)
│   └── contribution_log.md             # Per-member task & evidence log (Issue #3 - M1)
├── src/
│   ├── __init__.py
│   ├── env/
│   │   ├── __init__.py
│   │   ├── gridworld.py                # GridworldEnv + P[s][a] transition model (Issue #1 - M1)
│   │   └── variants.py                 # 3 single-factor unseen variants for Bonus (Issue #8)
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── value_iteration.py          # Value Iteration solver (Issue #2 - M1)
│   │   ├── q_learning.py               # Tabular Q-Learning agent (Issue #4 - M2)
│   │   └── reinforce.py                # PyTorch REINFORCE agent (Issue #5 - M2)
│   ├── evaluation/                     # Eval runner, seeding & metrics aggregation (Issue #6 - M2)
│   │   └── __init__.py
│   └── experiments/
│       ├── __init__.py
│       ├── run_experiments.py          # Unified 5-seed train + 100-ep eval + plots (Issue #6 - M2)
│       └── run_bonus_robustness.py     # Frozen-policy held-out robustness runner (Issue #8)
├── tests/
│   ├── test_env.py                     # Gridworld & P[s][a] unit tests (Issue #1 - M1)
│   ├── test_value_iteration.py         # Value Iteration unit tests (Issue #2 - M1)
│   ├── test_q_learning.py              # Q-Learning unit tests (Issue #4 - M2)
│   ├── test_reinforce.py               # REINFORCE unit tests (Issue #5 - M2)
│   └── test_bonus_variants.py          # Variant compatibility & frozen-policy tests (Issue #8)
├── results/
│   ├── metrics.csv                     # Summary & per-seed metrics table (Issue #6 - M2)
│   ├── metrics.json                    # Full raw metrics, curves & runtime logs (Issue #6 - M2)
│   ├── bonus_config.json               # Exact variant configs, seeds & frozen metadata (Issue #8)
│   ├── bonus_robustness_per_seed.csv   # Raw per-seed eval across baseline + 3 variants (Issue #8)
│   ├── bonus_robustness_summary.csv    # Mean, std, 95% CI & baseline deltas (Issue #8)
│   └── figures/                        # All required plots, heatmaps & bonus charts (Issues #6, #8)
├── report/
│   ├── report.md                       # Final technical report source (Issue #3 - M1)
│   └── report.pdf                      # Compiled PDF report (Issue #3 - M1)
└── presentation/                       # Presentation slides & demo materials (Issue #3 - M1)
```

---

## 4. The Six Complete GitHub Issues & Task Checklists

---

### ISSUE #1 — `[Environment] Design and Implement the Gridworld Environment`

- **Milestone:** Milestone 1 — Environment and Dynamic Programming
- **Sole Assignee:** **Member 1**
- **Labels:** `environment`, `design`, `testing`
- **Dependencies:** None (root blocker for Issues #2, #4, #5, #6, #3)

#### Objective
Design and implement a custom deterministic 6×6 Gridworld environment that serves as the single common environment for Value Iteration, Tabular Q-Learning, and REINFORCE.

#### Technical Requirements
- **Grid Dimensions:** 6×6 zero-indexed coordinates `(row, col)` with `row, col in {0..5}`.
- **Canonical Map (9 fixed obstacles `X`):**
  ```text
  S  .  .  X  .  C1
  .  X  .  X  .  .
  .  X  .  .  .  .
  .  .  X  X  .  .
  .  .  .  X  .  X
  C0 X  .  .  .  G
  ```
  - Start `S`: `(0, 0)`
  - Goal `G`: `(5, 5)`
  - Single-use collectibles: `C0` at `(5, 0)`, `C1` at `(0, 5)`
  - 9 Obstacles `X`: `(0,3), (1,1), (1,3), (2,1), (3,2), (3,3), (4,3), (4,5), (5,1)`
- **State Space (144 states):**
  - State tuple: `(row, col, collected_mask)` with a 2-bit collectible mask `collected_mask in {0, 1, 2, 3}` (`6 * 6 * 4 = 144`).
  - Bijective encoding: `state_id = (row * 6 + col) * 4 + collected_mask`.
- **Action Space:**
  - `0: LEFT`, `1: DOWN`, `2: RIGHT`, `3: UP`.
- **Reward Structure:**
  - Reaching the goal: `+10`
  - Collecting a collectible for the first time: `+2`
  - Normal movement: `-0.1`
  - Collision with an obstacle or boundary: `-0.5` (agent stays in current cell)
- **Episode Horizon & Termination:**
  - Maximum episode length: `60` steps.
  - Explicitly distinguish `terminated` (reaching Goal `(5,5)`) vs `truncated` (`step_count >= 60`).
- **Required Interface:**
  - `reset(seed=None)`
  - `step(action)` -> returns `(observation, reward, terminated, truncated, info)` (Gymnasium-style 5-tuple)
  - `get_state()`
  - `is_terminal(state)`
  - `render()`
  - `encode_state(state)`
  - `decode_state(state_id)`
  - `build_transition_model()` -> exposes `P[state][action] = [(probability, next_state, reward, is_terminal)]` with probabilities summing to `1.0` (deterministic).

#### Detailed Task Checklist
- [ ] **1.1** Write formal MDP specification in `docs/mdp_spec.md` (states, actions, transitions, reward rules, terminal vs truncated conditions, Markov property proof for the 2-bit mask, and exact convention for goal/collectible step reward overlap).
- [ ] **1.2** Create state-transition diagram / grid map illustration and `step()` flowchart/pseudocode in `docs/mdp_spec.md` (satisfies PDF Rubric §1.4).
- [ ] **1.3** Implement `GridworldEnv` in `src/env/gridworld.py` with `encode_state`, `decode_state`, `get_state`, `is_terminal`, `reset`, `step`, and `render`.
- [ ] **1.4** Implement `build_transition_model()` generating `P[state][action]` for all `144 x 4` pairs, plus probability-sum sanity verification (`sum(probs) == 1.0`, adapted from Lab 4).
- [ ] **1.5** Write unit tests in `tests/test_env.py` verifying:
  - All 144 `encode_state` / `decode_state` round-trips.
  - Boundary and obstacle collisions stay in place and return `-0.5`.
  - `C0` and `C1` award `+2` **only on first visit** (re-visiting yields normal `-0.1`).
  - Goal `(5, 5)` sets `terminated=True, truncated=False`; step `60` sets `terminated=False, truncated=True`.
  - Every `(s, a)` in `P[s][a]` matches `env.step(a)` deterministically and sums to `1.0`.

#### Deliverables
- `src/env/gridworld.py`
- `tests/test_env.py`
- `docs/mdp_spec.md`

#### Acceptance Criteria
- `pytest tests/test_env.py` passes 100% with zero skipped tests.
- `P[s][a]` covers all 144 states × 4 actions with probability sums equal to `1.0`.
- `docs/mdp_spec.md` contains the canonical map, state-transition illustration, and environment flowchart/pseudocode.

---

### ISSUE #2 — `[Dynamic Programming] Implement Value Iteration Algorithm from Scratch`

- **Milestone:** Milestone 1 — Environment and Dynamic Programming
- **Sole Assignee:** **Member 1**
- **Labels:** `dp`, `algorithm`, `testing`
- **Dependencies:** **Blocked by Issue #1** (requires `env.P` from `build_transition_model()`)

#### Objective
Implement the Value Iteration algorithm from scratch in NumPy using the transition model `P` provided by Issue #1.

#### Technical Requirements
- Pure NumPy implementation using `env.P` (or `env.build_transition_model()`).
- Bellman optimality update:
  $$V_{k+1}(s) = \max_{a \in \{0,1,2,3\}} \sum_{s'} P(s' \mid s, a)\left[ r + \gamma \cdot (1 - \text{is\_terminal}) \cdot V_k(s') \right]$$
- Hyperparameters: `gamma = 0.99`, `theta = 1e-6`.
- Track maximum value change `delta = max(|V_next - V|)` per iteration and stop when `delta < theta`.
- Do **not** bootstrap from terminal transitions (`(1 - is_terminal)` mask).
- Extract deterministic greedy optimal policy $\pi^*(s)$ from converged $V^*(s)$.
- Implement `select_action(state)` plus checkpoint `save` and `load` for the learned value function and policy.
- Record and return iteration count, `delta` convergence trace, converged `V`, extracted `policy`, and runtime.

#### Detailed Task Checklist
- [ ] **2.1** Implement `ValueIterationAgent` in `src/agents/value_iteration.py` with `solve()`, `extract_policy()`, `select_action(state)`, `save(path)`, and `load(path)`.
- [ ] **2.2** Verify terminal states remain fixed at `0.0` (no bootstrapping past `is_terminal=True`).
- [ ] **2.3** Track `deltas` list, `iterations`, and wall-clock `train_time_sec` in returned training/convergence metadata.
- [ ] **2.4** Implement standalone CLI/main execution block or helper so VI can run independently.
- [ ] **2.5** Write unit tests in `tests/test_value_iteration.py`:
  - Verify exact convergence on a small deterministic grid with hand-computed $V^*(s)$.
  - Verify `delta < 1e-6` upon stopping and `V[terminal] == 0.0`.
  - Verify `save()` -> `load()` produces identical `V`, `policy`, and `select_action()` outputs.
  - Verify extracted $\pi^*$ achieves 100% goal reachability on the 6×6 canonical Gridworld.

#### Deliverables
- `src/agents/value_iteration.py`
- `tests/test_value_iteration.py`
- Saved/exportable converged value function, optimal policy, and iteration/convergence logs.

#### Acceptance Criteria
- `pytest tests/test_value_iteration.py` passes 100%.
- Value Iteration converges cleanly under `theta = 1e-6` with monotonic residual decay and solves the 6×6 Gridworld optimally.

---

### ISSUE #3 — `[Integration] Integrate Project Components and Prepare Final Submission`

- **Milestone:** Milestone 3 — Evaluation and Final Submission
- **Sole Assignee:** **Member 1**
- **Labels:** `integration`, `docs`, `report`
- **Dependencies:** **Final completion blocked by Issues #1, #2, #4, #5, and #6** *(README outline, report skeleton, and ongoing `contribution_log.md` entries can be drafted earlier, but final results and comparative sections must wait for Issue #6).*

#### Objective
Integrate the Gridworld environment and all three algorithms into one coherent, reproducible project and produce all final submission deliverables (`README.md`, written report, presentation, and contribution log).

#### Technical Requirements
- Verify seamless integration of `GridworldEnv` with Value Iteration, Q-Learning, and REINFORCE under identical state encoding, action space, and reward rules.
- Ensure each algorithm can be executed independently as well as through the unified pipeline.
- Organize repository cleanliness (`requirements.txt`, imports, CLI commands).
- Write final technical report (`report/report.md` and compiled `report/report.pdf`) containing the **7 required sections**:
  1. Introduction and Problem Definition
  2. Environment and MDP Formulation
  3. Algorithms and Mathematical Background
  4. Implementation Details
  5. Experimental Setup and Evaluation Metrics
  6. Results and Comparative Analysis
  7. Conclusion and Future Work *(plus explicit subsection/table covering Challenges, Limitations, References, and Team Contribution Table to satisfy PDF Page 3)*
- Prepare presentation materials in `presentation/`.
- Maintain `docs/contribution_log.md` documenting each member's specific tasks and evidence (code modules, tests, figures, report sections).

#### Detailed Task Checklist
- [ ] **3.1** Create `requirements.txt` and initial `README.md` skeleton (early/parallel prep).
- [ ] **3.2** Draft Sections 1–4 of `report/report.md` once Issues #1, #2, #4, #5 interfaces stabilize.
- [ ] **3.3** After Issue #6 completes, verify end-to-end execution of environment, all 3 standalone agents, `run_experiments.py`, and `pytest`.
- [ ] **3.4** Integrate verified numbers and figure paths from `results/metrics.csv`, `results/metrics.json`, and `results/figures/` into `report/report.md` Sections 5 & 6 (never fabricate or manually alter metrics).
- [ ] **3.5** Complete Section 7 (Conclusion, Limitations, References, Future Work) and embed/link the **Team Contribution Table** matching `docs/contribution_log.md`.
- [ ] **3.6** Export `report/report.pdf` with numbered tables, labeled figures, and clean equations.
- [ ] **3.7** Finalize `README.md` with exact clone-to-run commands for tests, individual agents, and full experiments.
- [ ] **3.8** Build presentation slides in `presentation/` and complete `docs/contribution_log.md` with commit/PR/file evidence for both members.

#### Deliverables
- `README.md`
- `report/report.md`
- `report/report.pdf`
- `presentation/`
- `docs/contribution_log.md`

#### Acceptance Criteria
- Clean execution of all tests (`pytest`) and documented README commands from repository root.
- `report/report.pdf` includes all 7 required sections, verified figures/tables from `results/`, limitations/references, and team contribution mapping.
- `docs/contribution_log.md` and `presentation/` are complete and ready for individual questioning.

---

### ISSUE #4 — `[Q-Learning] Implement Tabular Q-Learning Algorithm from Scratch`

- **Milestone:** Milestone 2 — RL Algorithms
- **Sole Assignee:** **Member 2**
- **Labels:** `td`, `algorithm`, `testing`
- **Dependencies:** **Blocked by Issue #1** (requires stable `GridworldEnv` `reset`/`step` interface)

#### Objective
Implement model-free Tabular Q-Learning from scratch in NumPy interacting solely through `GridworldEnv.reset()` and `step()`.

#### Technical Requirements
- Pure NumPy implementation; **strictly forbidden from accessing `env.P`**.
- Q-table dimensions: `Q.shape = (144, 4)`.
- Hyperparameters: `alpha = 0.1`, `gamma = 0.99`, `eps_start = 1.0`, `eps_min = 0.05`, configurable `eps_decay`.
- $\epsilon$-greedy action selection with uniform random tie-breaking among maximal Q-values (avoiding `np.argmax` zero-index bias).
- TD Update:
  - If `terminated` is `True` (Goal reached): `target = reward` (no bootstrapping).
  - Otherwise (including `truncated=True` timeouts): `target = reward + gamma * np.max(Q[next_state])`.
  - `Q[s, a] = Q[s, a] + alpha * (target - Q[s, a])`.
- Handle episode truncation explicitly (end episode loop on `terminated or truncated`, without zeroing future value on truncation).
- Record per-episode training history (`episode_rewards`, `episode_steps`, `episode_success`, `collectibles_collected`, `collisions`, `epsilons`, `train_time_sec`).
- Support deterministic greedy evaluation (`explore=False`), plus saving/loading Q-table checkpoints (`.npy`/`.npz`).

#### Detailed Task Checklist
- [ ] **4.1** Implement `QLearningAgent` in `src/agents/q_learning.py` (`select_action`, `update`, `train`, `save`, `load`).
- [ ] **4.2** Implement random tie-breaking in greedy `select_action(state, explore=False/True)` and configurable exponential/linear $\epsilon$-decay.
- [ ] **4.3** Enforce `terminated` vs `truncated` distinction in TD target calculation and training loop.
- [ ] **4.4** Add standalone runner/entry point to train, checkpoint, and print evaluation results independently.
- [ ] **4.5** Write unit tests in `tests/test_q_learning.py`:
  - Assert `Q.shape == (144, 4)` and confirm agent never reads `env.P`.
  - Verify exact numerical Q-update for both `terminated=True` and `terminated=False, truncated=True`.
  - Verify random tie-breaking works when Q-values are equal, and greedy mode is deterministic when a strict maximum exists.
  - Verify `save()` / `load()` preserves `Q` exactly.

#### Deliverables
- `src/agents/q_learning.py`
- `tests/test_q_learning.py`
- Trained Q-table checkpoint, training history, and evaluation results (integrated in Issue #6).

#### Acceptance Criteria
- `pytest tests/test_q_learning.py` passes 100%.
- Agent learns solely via `reset()` / `step()` and achieves high success rate and positive collectible-gathering return on the 6×6 Gridworld.

---

### ISSUE #5 — `[REINFORCE] Implement Policy Gradient Algorithm from Scratch`

- **Milestone:** Milestone 2 — RL Algorithms
- **Sole Assignee:** **Member 2**
- **Labels:** `policy-gradient`, `algorithm`, `testing`
- **Dependencies:** **Blocked by Issue #1** (requires stable `GridworldEnv` `decode_state` / `reset` / `step`)

#### Objective
Implement the REINFORCE Monte Carlo Policy Gradient algorithm from scratch using PyTorch on the 6×6 Gridworld.

#### Technical Requirements
- Built from scratch using PyTorch (`torch.nn`, `torch.distributions.Categorical`, `torch.optim.Adam`).
- **14-Dimensional State Feature Representation:**
  - `6`-dim one-hot row + `6`-dim one-hot column + `2`-dim collectible-mask bits (`[bit0, bit1]`).
- **Policy Network Architecture:**
  ```text
  Input (14)
      ↓
  Linear (64) + ReLU
      ↓
  Linear (64) + ReLU
      ↓
  Linear (4) → Action Logits
  ```
- Action distribution: `torch.distributions.Categorical(logits=logits)`.
- Discounted returns with `gamma = 0.99`: $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k$ (standardized per episode for variance reduction when trajectory length $> 1$).
- Optimizer: `Adam` with configurable learning rate (e.g., `lr = 1e-3`).
- Gradient clipping: `torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)`.
- REINFORCE loss: $\mathcal{L}(\theta) = -\sum_t \log \pi_\theta(a_t \mid s_t) \cdot \tilde{G}_t$.
- **Train vs Eval Mode:** Sample stochastically via `dist.sample()` during training; select deterministically via `torch.argmax(logits)` during evaluation.
- Correctly handle `terminated` and `truncated` episode endings (episode ends on `terminated or truncated`, returns computed up to final step).
- Support saving and loading model checkpoints (`.pt`) and recording training history.

#### Detailed Task Checklist
- [ ] **5.1** Implement `encode_features(state_id)` (14-dim tensor), `PolicyNetwork(nn.Module)`, and `REINFORCEAgent` in `src/agents/reinforce.py`.
- [ ] **5.2** Implement `select_action(state, deterministic=False)`, `compute_returns(rewards, gamma)`, `train(env, ...)`, `save(path)`, and `load(path)`.
- [ ] **5.3** Implement gradient clipping (`max_norm=1.0`) and safe return normalization (handle `len(returns) == 1` or zero-std edge cases without `NaN`).
- [ ] **5.4** Add standalone runner/entry point to train, checkpoint, and evaluate independently.
- [ ] **5.5** Write unit tests in `tests/test_reinforce.py`:
  - Verify 14-dim input encoding (`shape == (14,)` and exact active indices for sample `(row, col, mask)` states).
  - Verify `PolicyNetwork` forward pass outputs `(4,)` logits.
  - Verify discounted return $G_t$ calculation against hand-computed trajectory values.
  - Verify one backward update produces non-zero parameter gradients without `NaN`s, and `save()` / `load()` preserves logits.

#### Deliverables
- `src/agents/reinforce.py`
- `tests/test_reinforce.py`
- Trained model checkpoint, training history, and evaluation results (integrated in Issue #6).

#### Acceptance Criteria
- `pytest tests/test_reinforce.py` passes 100%.
- Training converges cleanly on the 6×6 Gridworld using stochastic sampling and evaluates deterministically without `NaN` gradients.

---

### ISSUE #6 — `[Evaluation] Train, Evaluate, and Compare All RL Algorithms`

- **Milestone:** Milestone 3 — Evaluation and Final Submission
- **Sole Assignee:** **Member 2**
- **Labels:** `evaluation`, `experiments`, `visualization`
- **Dependencies:** **Blocked by Issues #1, #2, #4, and #5** *(evaluation module scaffolding can begin right after #1, but full experiment runs require #2, #4, #5).*

#### Objective
Build a unified, reproducible experimental pipeline to train, evaluate, log, and visualize Value Iteration, Tabular Q-Learning, and REINFORCE under identical conditions.

#### Technical Requirements
- **Training Seeds (5 independent runs):** `[42, 43, 44, 45, 46]` for Q-Learning and REINFORCE; evaluate Value Iteration convergence and runtime across repeated timing runs.
- **Evaluation Protocol:** Evaluate each trained model over `100` episodes using evaluation seeds `10000..10099` under identical environment/reward conditions.
- **Reproducible Seeding:** Centralize RNG seeding (`random`, `numpy`, `torch`) before each training/evaluation run.
- **Metrics Required (`results/metrics.csv` & `results/metrics.json`):**
  1. Mean episode reward
  2. Standard deviation of episode reward
  3. Success rate
  4. Average episode length
  5. Average number of collectibles collected
  6. Collision count
  7. Training time (seconds)
  8. Convergence information (DP iterations & `delta` trace; RL learning curve convergence)
- **Visualizations Required (`results/figures/`):**
  1. Training reward curves (with mean ± std across the 5 training seeds + VI reference ceiling)
  2. Success-rate curves over training
  3. Value Iteration Bellman residual (`delta`) convergence plot
  4. Value-function heatmap ($V^*(s)$ / $\max_a Q(s, a)$)
  5. Policy arrows visualization overlaid on the 6×6 Gridworld
  6. Comparative performance plots across all 3 methods
- **Critical Statistical Reporting Requirement:** Because the 6×6 Gridworld is deterministic with a fixed map, repeated evaluation episodes for a deterministic policy yield identical rollouts. **Do not present repeated identical evaluation episodes as independent environmental samples**; report variability (`mean ± std`) across the **5 independent training seeds** (and explicitly explain deterministic evaluation behavior in logs/analysis).

#### Detailed Task Checklist
- [ ] **6.1** Build reproducible seeding utility and unified evaluator in `src/evaluation/` (compute all 8 required metrics consistently across VI, Q-Learning, and REINFORCE).
- [ ] **6.2** Implement `src/experiments/run_experiments.py` to run Value Iteration + 5-seed Q-Learning + 5-seed REINFORCE, evaluate on seeds `10000..10099`, save checkpoints, and export `results/metrics.csv` and `results/metrics.json`.
- [ ] **6.3** Implement visualization generator (inside `src/evaluation/` or `src/experiments/`) producing all 6 required figures in `results/figures/` at 300 DPI.
- [ ] **6.4** Verify deterministic reproducibility: running `run_experiments.py` twice with the same seeds yields identical `metrics.csv` values (excluding wall-clock timing).
- [ ] **6.5** Inspect all generated figures and CSV/JSON schemas with Member 1 prior to Issue #3 report integration.

#### Deliverables
- `src/evaluation/`
- `src/experiments/run_experiments.py`
- `results/metrics.csv`
- `results/metrics.json`
- `results/figures/` (all 6 required plots)

#### Acceptance Criteria
- Single command runs the full 5-seed training + 100-episode evaluation + figure generation cleanly.
- `metrics.csv` and `metrics.json` contain all 8 required metrics with explicit seed-level variability.
- All 6 required visualizations exist in `results/figures/` with legible titles, axes, legends, and units.

---

### ISSUE #8 (BONUS) — `[Bonus] Held-Out Robustness Evaluation Under Unseen Environment Variants`

- **Milestone:** Milestone 3 — Evaluation, Bonus Robustness & Final Submission
- **Sole Assignee:** **Member 2** *(or designated Bonus Owner)*
- **Labels:** `bonus`, `robustness`, `evaluation`, `experiments`, `visualization`
- **Dependencies:** **Blocked by Issues #1, #2, #4, #5, and #6** *(must load the frozen trained policies from the original canonical environment; feeds into Issue #3/#7 Final Report & Presentation).*
- **Rubric Value:** Optional Advanced Bonus Challenge — **up to +5 points** (Official AIE322 Project PDF §6).

#### Objective
Conduct a strict **held-out robustness experiment** (not a second training task) to test whether the three trained RL agents (**Value Iteration**, **Tabular Q-Learning**, and **REINFORCE**) retain performance when the 6×6 Gridworld changes along three isolated, unseen factors never experienced during training or hyperparameter selection.

#### Mandatory Procedure & Technical Requirements (PDF §6 a–e)
- **(a) Train on the Original Game Only (≥ 5 Seeds per Method):**
  - All agents are trained strictly on the canonical 6×6 Gridworld (`GridworldEnv`) using **5 independent training seeds** (`[42, 43, 44, 45, 46]`).
  - For **Value Iteration** (deterministic DP), record all 5 seed-aligned runs (explicitly noting that deterministic synchronous VI yields identical $V^*$ and $\pi^*$ across seeds, i.e., zero training-seed variance) so all three methods share an identical 5-seed evaluation schema.
- **(b) Three Single-Factor Held-Out Variants (Change Exactly One Factor at a Time):**
  - Keep observation space (`state_id in 0..143` / 14-dim feature vector), action space (`0..3`), `max_steps = 60`, and success criterion (`terminated == True` at Goal `(5, 5)`) **100% compatible** with the trained agents.
  - **Never** use any variant for training, tuning, or checkpoint selection.
  - **Variant 1 — Starting-State Distribution Shift (`variant_start_dist`):**
    - *Changed factor:* Replace fixed start `(0, 0)` with uniform random sampling over all valid walkable non-terminal start cells (excluding obstacles, goal, and uncollected collectible coordinates — or all non-goal walkable cells, explicitly documented in `bonus_config.json`).
    - *Unchanged:* Deterministic transitions and canonical reward schedule.
  - **Variant 2 — Transition Dynamics Shift (`variant_transition_slip`):**
    - *Changed factor:* Stochastic action slip with probability $p = 0.20$: with probability $1 - p$ the intended action executes; with probability $p$ a uniformly random action (or perpendicular slip) executes instead.
    - *Unchanged:* Fixed start `(0, 0)` and canonical reward schedule.
  - **Variant 3 — Reward Schedule Shift (`variant_reward_shift`):**
    - *Changed factor:* Reduce one reward type — reduce `collectible_reward` from `+2.0` to `+0.0` (or `+0.2`, keeping `goal_reward = +10.0`, `step_reward = -0.1`, `collision_reward = -0.5` untouched).
    - *Unchanged:* Fixed start `(0, 0)` and deterministic transition dynamics.
    - *Why this design is insightful:* Reducing the collectible reward tests whether agents over-committed to the 12-step `C0` detour (`+9.00` when `C0 = 0.0`) lose to shorter direct-path policies (`+9.10`), directly probing method ranking inversion!
- **(c) Strictly Freeze and Test (Zero Retraining, Fine-Tuning, or Re-Planning):**
  - Load frozen checkpoints saved from the original canonical training runs (`results/checkpoints/`).
  - **Strictly forbidden:** Do **not** retrain, fine-tune, update Q-tables/weights, or re-run Value Iteration (`solve()`) on any test variant.
  - Evaluate all three frozen methods on **4 conditions** (`original_baseline`, `variant_start_dist`, `variant_transition_slip`, `variant_reward_shift`) using **≥ 100 held-out episodes per training seed per condition** (e.g., `100` episodes × `5` seeds = `500` episodes per method per condition on disjoint held-out seeds `20000..20099`).
  - Keep `max_steps = 60` and success definition (`terminated == True`, never `truncated`) identical across all conditions.
- **(d) Statistical Performance Analysis & Baseline Deltas:**
  - Report **mean episode return** and **goal-reaching success rate** with **standard deviation (`std`) and 95% Confidence Interval (`95% CI`)** for every `(method, condition)` pair.
  - Compute and report the exact **performance change relative to the original baseline**:
    - $\Delta \text{Return} = \bar{R}_{\text{variant}} - \bar{R}_{\text{baseline}}$ (and % change)
    - $\Delta \text{Success} = \bar{S}_{\text{variant}} - \bar{S}_{\text{baseline}}$ (in percentage points)
  - Generate clear tables (`results/bonus_robustness_summary.csv`) and publication-grade 300-DPI plots (`results/figures/bonus_robustness_comparison.png` and `results/figures/bonus_robustness_deltas.png`).
- **(e) Robustness Discussion, Failure Cases & Full Reproducibility:**
  - Analyze which method is most robust overall and per variant.
  - Explicitly document **whether the method ranking changes** across the 3 unseen variants compared to the canonical baseline.
  - Extract and analyze **at least two concrete failure cases** (logged trajectories/states showing *why* a frozen policy fails — e.g., unvisited upper-right start state under `variant_start_dist` causing a loop/truncation; off-corridor slip collision trap under `variant_transition_slip`; suboptimal detour cost under `variant_reward_shift`).
  - Save complete reproducibility artifacts: runnable evaluation script, `results/bonus_config.json` (variant parameters, training seeds, eval seeds, checkpoint paths), raw per-seed CSV, aggregated summary CSV, failure-case trace JSON, and figures.

#### Detailed Task Checklist
- [ ] **8.1** Implement/refine the three single-factor held-out variants in `src/env/variants.py` (`variant_start_dist`, `variant_transition_slip`, `variant_reward_shift`) ensuring exact interface compatibility and single-factor isolation.
- [ ] **8.2** Write unit tests in `tests/test_bonus_variants.py` verifying: (1) each variant changes **only** its designated factor, (2) observation/action spaces and `max_steps=60` are unchanged, (3) frozen policies are never mutated during evaluation (`Q`, `V`, `policy`, and PyTorch `state_dict` checksums remain bit-identical before vs. after evaluation).
- [ ] **8.3** Implement reproducible frozen-policy evaluation runner (`scripts/run_bonus_robustness.py`) loading all 5-seed checkpoints for VI, Q-Learning, and REINFORCE, evaluating `100` held-out episodes per training seed per condition (`500` episodes/method/condition) with zero retraining/re-planning.
- [ ] **8.4** Compute and export `results/bonus_config.json`, `results/bonus_robustness_per_seed.csv`, `results/bonus_robustness_summary.csv` (mean, std, 95% CI, $\Delta \text{Return}$, $\Delta \text{Success}$, and method rank per condition), and `results/bonus_failure_cases.json` (≥ 2 concrete failure trajectories).
- [ ] **8.5** Generate 300-DPI visualizations in `results/figures/`: (1) grouped Return & Success Rate comparison across baseline + 3 variants with error bars/95% CI, and (2) baseline-delta ($\Delta$) robustness drop chart / heatmap.
- [ ] **8.6** Integrate the complete Bonus Robustness subsection (tables, plots, ranking-shift analysis, ≥ 2 concrete failure cases, and reproducibility instructions) into `report/AIE322_Report.md/.pdf`, `docs/presentation_slides.pdf`, and `README.md`.

#### Deliverables
- `src/env/variants.py` (3 single-factor variants: start distribution, transition dynamics, reward schedule)
- `tests/test_bonus_variants.py`
- `scripts/run_bonus_robustness.py`
- `results/bonus_config.json`
- `results/bonus_robustness_per_seed.csv`
- `results/bonus_robustness_summary.csv`
- `results/bonus_failure_cases.json`
- `results/figures/bonus_robustness_comparison.png` & `results/figures/bonus_robustness_deltas.png`
- Dedicated Bonus Robustness section in the final report, slides, and README.

#### Acceptance Criteria
- All three variants alter **strictly one factor at a time** (start distribution, transition dynamics, reward schedule) with 100% compatible observation/action interfaces.
- Zero retraining, fine-tuning, or re-planning occurs on any test variant (verified programmatically by frozen-weight/table invariance tests).
- At least `5` training seeds per method × `100` held-out evaluation episodes per seed per condition are recorded cleanly.
- Summary tables and plots report mean, std/95% CI, and explicit performance deltas ($\Delta$) against the original baseline.
- Report explains overall robustness, method ranking changes across conditions, and at least two concrete logged failure cases, with full one-command reproducibility.

---

## 5. Issue Dependencies & Execution Order

```text
Milestone 1: Environment & DP
  [Issue #1: GridworldEnv & MDP Spec] (Member 1)
         │
         ├──────────────────────────┬──────────────────────────┐
         ▼                          ▼                          ▼
  [Issue #2: Value Iter.]    [Issue #4: Q-Learning]    [Issue #5: REINFORCE]
       (Member 1)                 (Member 2)                (Member 2)
         │                          │                          │
         └──────────────────────────┴──────────────────────────┘
                                    │
                                    ▼
Milestone 3: Eval, Bonus & Submission
                     [Issue #6: Train, Eval & Viz] (Member 2)
                                    │
                                    ▼
              [Issue #8 (Bonus): Unseen Robustness Eval] (Member 2)
                                    │
                                    ▼
                     [Issue #3: Integration & Report] (Member 1)
```

| Issue | Sole Assignee | Milestone | Hard Blockers (Must Finish First) | Unblocks |
| :--- | :--- | :--- | :--- | :--- |
| **#1** | Member 1 | Milestone 1 | None | #2, #4, #5, #6 (scaffolding), #3 (drafting) |
| **#2** | Member 1 | Milestone 1 | #1 | #6, #8, #3 |
| **#4** | Member 2 | Milestone 2 | #1 | #6, #8, #3 |
| **#5** | Member 2 | Milestone 2 | #1 | #6, #8, #3 |
| **#6** | Member 2 | Milestone 3 | #1, #2, #4, #5 | #8 (frozen checkpoints), #3 (final results & integration) |
| **#8 (Bonus)** | Member 2 | Milestone 3 | #1, #2, #4, #5, #6 *(frozen models)* | #3 (bonus report section & slides) |
| **#3** | Member 1 | Milestone 3 | #1, #2, #4, #5, #6, #8 *(for final completion)* | Final Project Submission |

---

## 6. Project Milestones

1. **Milestone 1 — Environment and Dynamic Programming**
   - **Issues:** Issue #1 (Member 1), Issue #2 (Member 1)
   - **Goal:** Verified 6×6 deterministic Gridworld MDP (`P[s][a]` validated), formal `docs/mdp_spec.md`, and working Value Iteration benchmark.
2. **Milestone 2 — RL Algorithms**
   - **Issues:** Issue #4 (Member 2), Issue #5 (Member 2)
   - **Goal:** Working, unit-tested from-scratch Tabular Q-Learning and PyTorch REINFORCE agents interacting through `GridworldEnv`.
3. **Milestone 3 — Evaluation, Bonus Robustness, and Final Submission**
   - **Issues:** Issue #6 (Member 2), Issue #8 Bonus (Member 2), Issue #3 (Member 1)
   - **Goal:** Multi-seed reproducible experiments (`metrics.csv`, `metrics.json`, `figures/`), strict frozen-policy robustness benchmark across 3 single-factor unseen variants (`bonus_robustness_*.csv`, `bonus_config.json`, failure-case logs, plots), full repo integration, `README.md`, `report/report.pdf`, `presentation/`, and `docs/contribution_log.md`.

---

## 7. Implementation Timeline (Two-Student Schedule)

Assuming a ~2.5-week (16-day) realistic academic sprint:

| Window | Milestone | Member 1 Focus | Member 2 Focus | Coordination Gate |
| :--- | :--- | :--- | :--- | :--- |
| **Days 1–3** | **M1 (Start)** | **Issue #1:** `docs/mdp_spec.md`, `gridworld.py`, `test_env.py`; confirm 2-student exception with instructor | Review `docs/mdp_spec.md` & `GridworldEnv` API; set up local PyTorch/NumPy environment | **Gate 1 (Day 3):** `GridworldEnv` merged & `test_env.py` green |
| **Days 4–7** | **M1 (Finish) & M2** | **Issue #2:** `value_iteration.py` & `test_value_iteration.py`; start `README.md` & Report §§1–2 skeleton | **Issue #4:** `q_learning.py` & `test_q_learning.py`; start **Issue #5** (`reinforce.py`) | **Gate 2 (Day 7):** VI & Q-Learning verified |
| **Days 8–10** | **M2 (Finish) & M3 (Prep)** | **Issue #3 (Prep):** Draft Report §§3–4, `requirements.txt`, `contribution_log.md` skeleton | **Issue #5:** Finish `reinforce.py` & `test_reinforce.py`; scaffold `src/evaluation/` (**Issue #6**) | **Gate 3 (Day 10):** All 4 unit test suites (`test_*.py`) green |
| **Days 11–13** | **M3 (Experiments)** | Review `evaluation/` protocol; draft presentation outline (`presentation/`) | **Issue #6:** Run 5-seed training, 100-ep eval, generate `metrics.csv`, `metrics.json`, and all 6 `figures/` | **Gate 4 (Day 13):** `results/` verified & frozen |
| **Days 14–16** | **M3 (Submission)** | **Issue #3 (Final):** Integrate results/figures into `report/report.md` -> `report.pdf`, finalize `README.md`, `presentation/`, `contribution_log.md` | Peer-review Report §§5–6 numbers against `metrics.json`; mock defense Q&A prep | **Final Gate (Day 16):** Full `pytest` + clean run pass |

---

## 8. Parallel Work Opportunities

Even with hard blockers from Issue #1 and Issue #6, the two students avoid idle waiting through **four parallel workstreams**:

1. **Right after Issue #1 finishes (Days 4–8):**
   - **Member 1** works on **Issue #2** (`Value Iteration`) while **Member 2** simultaneously builds **Issue #4** (`Q-Learning`) and **Issue #5** (`REINFORCE`). Zero file overlap!
2. **During Milestone 2 (Days 6–10):**
   - While **Member 2** finishes **Issue #5** and scaffolds `src/evaluation/` (**Issue #6**), **Member 1** writes the **non-results sections** of **Issue #3** (`README.md` structure, `requirements.txt`, `docs/contribution_log.md` setup, and `report/report.md` Sections 1–4).
3. **During Issue #6 Experiment Execution (Days 11–13):**
   - While **Member 2** runs and tunes 5-seed Q-Learning / REINFORCE and builds plots, **Member 1** builds the slide template in `presentation/` and writes integration verification checks.
4. **During Final Review (Days 14–16):**
   - **Member 1** compiles `report/report.pdf` while **Member 2** cross-audits every table/plot number and prepares defense explanations for DP/MDP.

---

## 9. Testing, Integration Strategy & Risk Mitigation

### Testing & Acceptance Summary
- **Per-Module Unit Tests (`pytest`):**
  - `tests/test_env.py` (Issue #1): State bijection (144 states), collisions (`-0.5`), one-time collectibles (`+2`), terminal vs truncated flags, `P[s][a]` sum `== 1.0`.
  - `tests/test_value_iteration.py` (Issue #2): Toy grid exact $V^*$, `delta < 1e-6`, `V[terminal] == 0.0`, checkpoint parity, optimal 6×6 solution.
  - `tests/test_q_learning.py` (Issue #4): Shape `(144, 4)`, no access to `env.P`, terminal vs truncated TD targets, tie-breaking, checkpoint parity.
  - `tests/test_reinforce.py` (Issue #5): 14-dim one-hot+mask features, logits shape `(4,)`, discounted $G_t$ math, non-zero grad flow, checkpoint parity.
- **System Integration & Reproducibility Check (Issue #3 + Issue #6):**
  - Verify all three agents execute both standalone and via `python -m src.experiments.run_experiments`.
  - Confirm identical `configs`/constants across `gridworld.py`, `value_iteration.py`, `q_learning.py`, and `reinforce.py`.

### Integration Risks & Mitigations
1. **Interface Drift Between Issue #1 and Issues #2/#4/#5:**
   - *Mitigation:* Freeze `GridworldEnv` method names (`reset`, `step`, `get_state`, `is_terminal`, `encode_state`, `decode_state`, `build_transition_model`) and `0..3` action IDs at **Gate 1** via PR review before starting Issues #2, #4, or #5.
2. **Collectible + Goal Reward Edge-Case Disagreement:**
   - *Mitigation:* Lock exact reward calculation in `docs/mdp_spec.md` during Issue #1 (e.g., whether stepping on `C0`/`C1` yields `+2.0 - 0.1 = +1.9` or `+2.0`, and Goal yields `+10.0` flat) so `P[s][a]` and `step()` are 100% identical.
3. **Checkpoint & History Schema Mismatch (Issues #2/#4/#5 -> Issue #6):**
   - *Mitigation:* Agree on a clean `select_action(state, deterministic=True)` signature and standard training history dictionary keys before Issue #6 runs `run_experiments.py`.
4. **REINFORCE Hyperparameter Instability or Slow Learning:**
   - *Mitigation:* Use the specified 14-dim binary feature vector (not scalar `state_id`), standardize returns $\tilde{G}_t$, clip gradients at `1.0`, and verify convergence on training seed `42` before running all 5 seeds `[42..46]`.
5. **Misrepresenting Deterministic Evaluation Variance (Issue #6):**
   - *Mitigation:* Because deterministic policies on a deterministic 6×6 map produce identical returns across evaluation seeds `10000..10099`, report `mean ± std` **across the 5 independent training seeds** and note deterministic rollout behavior explicitly in `report/report.md`.
6. **Report Section vs. Official PDF Rubric Mismatch (Issue #3):**
   - *Mitigation:* Follow Issue #3's 7 report sections while explicitly including **Limitations, References, and the Team Contribution Table** inside Section 7 (and `docs/contribution_log.md`) so the report satisfies both Issue #3 and PDF Page 3.
7. **Accidental Re-Planning, Weight Mutation, or Multi-Factor Contamination in Bonus Robustness (Issue #8):**
   - *Mitigation:* Enforce single-factor isolation in `tests/test_bonus_variants.py`, assert cryptographic/array equality of `V`, `Q`, `policy`, and PyTorch `state_dict` before and after evaluation, prohibit calling `solve()`/`train()`/`update()` inside `run_bonus_robustness.py`, and keep variant evaluation seeds strictly separate from training/tuning.

### Recommended Two-Person Git Workflow
- Protect `main`; work on issue-scoped branches (`feat/1-gridworld-env`, `feat/2-value-iteration`, `feat/4-q-learning`, `feat/5-reinforce`, `feat/6-evaluation`, `docs/3-integration-report`).
- Every PR closes one issue, requires `pytest` passing, and is reviewed by the *other* teammate before merging so both understand every line of code.

---

## 10. Final Submission Checklist

Verify every item below before final submission (cross-checked against Issues #1–#6 and PDF Page 4 Deliverables):

- [ ] **Admin Confirmation:** Instructor approval for 2-student team & confirmed Fall 2026 submission date recorded.
- [ ] **Issue #1 (Member 1):** `src/env/gridworld.py`, `tests/test_env.py` passing, `docs/mdp_spec.md` complete with canonical 6×6 map, diagrams, and flowchart.
- [ ] **Issue #2 (Member 1):** `src/agents/value_iteration.py` from scratch (`gamma=0.99`, `theta=1e-6`), `tests/test_value_iteration.py` passing, converged `V` and policy saved.
- [ ] **Issue #4 (Member 2):** `src/agents/q_learning.py` from scratch (no `env.P`, `(144,4)` table, tie-breaking, truncation handling), `tests/test_q_learning.py` passing.
- [ ] **Issue #5 (Member 2):** `src/agents/reinforce.py` from scratch (14-dim input, `64-64-4` logits MLP, `Categorical`, `grad_clip=1.0`), `tests/test_reinforce.py` passing.
- [ ] **Issue #6 (Member 2):** `src/evaluation/` & `src/experiments/run_experiments.py` executed cleanly over seeds `[42..46]` and eval seeds `10000..10099`; `results/metrics.csv`, `results/metrics.json`, and all 6 required plots in `results/figures/` verified.
- [ ] **Issue #8 — Bonus Robustness (Member 2):** 3 single-factor held-out variants (start distribution, transition slip, reward schedule) evaluated strictly on frozen 5-seed policies (`≥ 100` eps/seed/condition, zero retraining/re-planning); `bonus_config.json`, `bonus_robustness_*.csv` (mean, std/95% CI, baseline $\Delta$), `bonus_failure_cases.json` (≥ 2 failure cases), and bonus plots verified and integrated into the report.
- [ ] **Issue #3 (Member 1):** Full repo integrated; `README.md`, `report/report.md`, `report/report.pdf` (7 sections + limitations/references/contribution table), `presentation/`, and `docs/contribution_log.md` complete.
- [ ] **Defense Readiness (Both):** Mock Q&A completed so both Member 1 and Member 2 can independently explain the MDP, Value Iteration, Q-Learning, REINFORCE, and experimental results.
