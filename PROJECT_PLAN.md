# AIE322 Advanced Machine Learning Project — Complete Technical Blueprint & GitHub Project Plan

---

## 1. Executive Project Overview

This blueprint defines a complete, end-to-end engineering and project management plan for the **AIE322 Advanced Machine Learning** project (**Gridworld Game**), tailored for a **two-student team** implementing all reinforcement learning (RL) algorithms from scratch in Python.

### Core Technical Direction
- **Environment:** A custom **6x6 deterministic Gridworld** (with an optional stochastic-slip mode for robustness testing and discussion) featuring a fixed Start cell `S`, fixed Goal cell `G`, impassable Obstacles `X`, and **2 single-use collectible rewards `C0`, `C1`**.
- **Markovian State Design:** Because collectibles disappear after pickup, the agent's `(row, col)` position alone is **non-Markovian**. We encode the state as `(row, col, collected_mask)` mapped to discrete integer IDs `0..143` ($6 \times 6 \times 2^2 = 144$ states), keeping the state space exact for Dynamic Programming and tabular Q-Learning while remaining compact for REINFORCE.
- **Three From-Scratch RL Algorithms:**
  1. **Dynamic Programming:** **Value Iteration** (using the environment's exposed transition model `P[s][a]`).
  2. **Temporal-Difference:** **Tabular Q-Learning** (model-free, off-policy, $\epsilon$-greedy interaction).
  3. **Policy-Based:** **REINFORCE** (Monte Carlo Policy Gradient with a lightweight 2-hidden-layer PyTorch MLP over a 14-dimensional structured binary state vector).
- **Distinction of Authority:**
  - *Explicitly required by the PDF:* Custom 2D game (Gridworld), obstacles + collectibles + goal, MDP formulation, diagram/flowchart, clear `reset`/`step` interface, 3 RL methods from scratch, shared environment/reward design, held-out evaluation episodes, metrics (reward, success rate, convergence, training time, variability), comparative tables/plots, 7-section written report, team contribution log, and live defense.
  - *Found in course notebooks:* Gymnasium API (`reset`/`step` 5-tuple), `MarkovDecisionProcess` transition-dictionary `P[s][a]` verification pattern, Bellman update loops, `evaluatePolicy`/`improvePolicy` DP structure, `seaborn` value heatmaps, and seeding/train-vs-test separation.
  - *Recommended engineering improvements:* Collectible bitmask for Markovianity, **Value Iteration** (filling the gap in Lab 6, which only provides Policy Evaluation and Policy Iteration), structured one-hot state features for REINFORCE, and multi-seed reproducible evaluation scripts.

> [!IMPORTANT]
> **Critical Policy Discrepancy (Team Size & Submission Date):**
> 1. **Team Size:** The official PDF (`Fall 2026 AIE322 Advanced Machine Learning Project.pdf`) explicitly states on **Page 1** and **Page 4**: *"Teams must contain five team members."* Your team currently has **two students**. **Action required before coding:** Confirm with your AIE322 instructor that a 2-student team exception is officially approved and whether rubric scope expectations remain identical.
> 2. **PDF Date Typo:** Page 4 of the PDF lists `Project Submission Deadline: 12-Dec-2025` despite the Fall 2026 filename—confirm the exact Fall 2026 submission date with the instructor.

---

## 2. Official Requirements Checklist

Derived strictly from `Fall 2026 AIE322 Advanced Machine Learning Project.pdf` (Pages 1–5; **15 Marks Total**):

| Rubric Category (Marks) | Official PDF Requirement | Implementation / Deliverable | Completion Evidence | Satisfying Module / Report Section | Validation / Test Method | Owner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Design the Game Environment (3 pts)** | **1.1** Choose/design simple 2D game (Gridworld) in Python | Custom 2D Gridworld with Pygame/Matplotlib rendering | Runnable `GridworldEnv` + visual grid map | `src/env/gridworld.py`; Report §1 | Unit test grid creation & visual frame render | Member 1 |
| | **1.2** Specify RL problem: states, actions, transitions, rewards, terminal conditions, assumptions | Formal MDP specification $(S, A, P, R, \gamma)$ | Written MDP spec + `P[s][a]` table | `docs/mdp_spec.md`; Report §2 | Verify `sum(P) == 1.0` for all `(s, a)` | Both (M1 lead) |
| | **1.3** Include Obstacles, Rewards (collectibles), and Goals | Fixed obstacles `X`, 2 collectibles `C0/C1`, Goal `G` | Environment config & transition tests | `src/env/gridworld.py`; Report §2 | Unit tests for obstacle block, coin pickup, goal end | Member 1 |
| | **1.4** State-transition diagram/grid map + pseudocode or flowchart for env logic | Grid layout diagram, state-transition graph, step pseudocode | Exported diagrams in `docs/figures/` | `docs/figures/`; Report §1 & §2 | Peer review diagram vs `step()` code | Member 1 |
| **2. Implement Environment & Agents (3 pts)** | **2.1.a** Working env + clear `reset`, `step` (next state, reward), termination interface | `reset()`, `step(action)`, `get_state()`, `is_terminal()`, `render()` | Passing env unit test suite | `src/env/gridworld.py`; `tests/test_env.py` | Automated tests on boundaries, reset, truncation | Member 1 |
| | **2.2.a** Dynamic Programming from scratch (Value Iteration or Policy Iteration) | Value Iteration solver using `env.P` | Converged $V^*$ & $\pi^*$, DP tests | `src/agents/value_iteration.py`; Report §3 | Verify optimal return matches shortest-path ground truth | Member 1 |
| | **2.2.b** Temporal-Difference from scratch (Q-Learning or SARSA) | Tabular Q-Learning agent with $\epsilon$-greedy | Learned Q-table, training logs, tests | `src/agents/q_learning.py`; Report §3 | Verify Q-table updates & high eval success rate | Member 2 |
| | **2.2.c** Policy-Based from scratch (Policy Gradient variant) | REINFORCE with PyTorch MLP + `Categorical` | Trained policy weights, training logs | `src/agents/reinforce.py`; Report §3 | Verify gradient step decreases loss & policy improves | Member 2 |
| | **2.3** Same game, reward design, comparable conditions; state method differences | Unified config + explicit DP vs model-free notes | Shared `configs/default.yaml` | `configs/default.yaml`; Report §4 | Config hash logged in every experiment output | Both |
| | **2.4** Readable modular code + comments on env, updates, train/eval | Clean package structure + docstrings & inline comments | Modular `src/` files + `README.md` | All `src/*.py`; `README.md` | Code review + `pytest` pass | Both |
| | **2.5** Visualization showing game and/or learned agent behavior | Gridworld render + value heatmap + policy arrows + episode GIF/Pygame demo | Saved PNGs + interactive/replay demo | `src/viz/plots.py`, `src/viz/renderer.py` | Visual inspection of generated figures & replay | Both (M1 env/DP, M2 curves) |
| **3. Agent Evaluation (2 pts)** | **3.1** Evaluate on multiple held-out episodes (not used for selection) under identical setup | Separate evaluation runner with fixed eval seeds | `results/eval_per_seed.csv` & `results/comparison_summary.csv` | `src/eval/evaluate.py`; Report §5 | Confirm eval seeds disjoint from training seeds | Both (M2 lead) |
| | **3.2** Report avg total reward, success rate, convergence curve, training time/efficiency | Learning curves, eval metrics, wall-clock & env-step/sweep counts | Metrics JSON + convergence plots | `src/eval/metrics.py`; Report §5 | Re-run `evaluate.py` & verify table matches JSON | Member 2 |
| | **3.3** Repeated runs / stated episode count + variability (std dev / range) | 5 independent random seeds x 100 eval episodes | Mean ± SD across seeds | `scripts/run_experiments.py`; Report §5 | Check JSON logs contain all 5 seed entries | Both |
| | **3.4** Compare methods via tables & plots; justify best method | Comparison table, bar/box plots, learning curves | Report tables & figures | `src/viz/plots.py`; Report §5 | Cross-check numeric claims against raw JSON | Both |
| | **3.5** Discuss limitations, challenges, impact of reward/state/hyperparameters | Analytical ablation/sensitivity & discussion | Sensitivity notes + qualitative analysis | Report §5 & §6 | Instructor/peer review against results | Both |
| **4. Written Report (2 pts)** | **4.1–4.7** Single professional report with labeled figures/tables & exact 7 sections | PDF/Markdown report covering Sections 1–7 | Compiled `report/AIE322_Report.pdf` | `report/` | Rubric checklist audit prior to submission | Both |
| **5. Team Contribution (2 pts)** | **5.1–5.3** *(Flagged: 5-member rule vs 2 members)* Contribution log + evidence + defense | Contribution log linking commits, PRs, modules, plots, report sections | `docs/CONTRIBUTION_LOG.md` + Git history | `docs/CONTRIBUTION_LOG.md`; Report §7 | Verify every file/figure has clear ownership & both understand all parts | Both |
| **6. Discussion (3 pts)** | Live presentation, individual questioning, & analytical depth of design/trade-off discussion | Slide deck + live/recorded demo + deep discussion of MDP/DP/TD/PG | Presentation slides + Q&A readiness | `docs/presentation_slides.pdf` + Report §5–6 | Mock Q&A cross-testing between Member 1 & Member 2 | Both |

---

## 3. Course Material Reusability Analysis

Every supplied notebook was inspected cell-by-cell. Below is the exact technical reusability audit:

| Source File | Relevant Content | Reusable Code/Logic | Required Modifications | Project Component |
| :--- | :--- | :--- | :--- | :--- |
| `AIE322_Lab4_Frozen_Lake_as_a_Markov_Decision_Process.ipynb` | Finite MDP formalization, episodic tasks, discrete state/action indexing, `P[s][a]` transition tuples `(prob, next_state, reward, is_terminal)` | `MarkovDecisionProcess` class & `__verify()` probability-sum sanity checks (Cell 24) | Generalize from 16 states to 144 `(row, col, mask)` states; support negative collision/step penalties & collectible rewards | `src/env/gridworld.py` (`build_transition_model()`) & `tests/test_env.py` |
| `AIE322-Lab5_-_Bellman_Equation.ipynb` | Deterministic vs stochastic Bellman optimality equations, `gamma` discounting, iterative backup structure | Nested `(state, action, next_state)` summation pattern in `bellman_eqn()` (Cell 9) | Replace hardcoded 4-state toy `reward()`/`transition_prob()` with `env.P[s][a]`; compute $V(s)$ with `delta` tolerance & terminal masking | `src/agents/value_iteration.py` |
| `AIE322-Lab6_-_DynamicProgramming.ipynb` | Iterative Policy Evaluation, Policy Improvement, Policy Iteration, value heatmaps, norm convergence tracking | `improvePolicy()` Q-value extraction (`qvaluesMatrix`, Cell 38), `grid_print()` `sns.heatmap` (Cell 28), `convergenceTrack` norm plot | Adapt into **Value Iteration** (Lab 6 lacks VI); add `(1 - is_terminal)` guard so terminal states do not bootstrap; add policy arrow overlay | `src/agents/value_iteration.py` & `src/viz/plots.py` |
| `AIE322_Lab1_CartPole_.ipynb` | Gymnasium `reset(seed=...)` & 5-tuple `step()`, reproducible RNG seeding (`random`, `np`, `tf`), evaluation loop structure | Seeding boilerplate (Cell 4) and multi-episode test loop & summary printout (Cell 8) | **Do NOT use** the network/training logic—Lab 1 uses supervised cloning on random games (`score >= 50`), **not** REINFORCE | `src/utils/seeding.py` & `src/eval/evaluate.py` |
| `AIE322-Lab2-Atari-SpaceInvaders.ipynb` | Train (`render_mode=None`) vs Eval (`render_mode="human"`) separation, API adapter wrapper, saving/reloading trained weights | `KerasRLEnv`-style clean wrapper concept (Cell 12) & save/reload verification workflow (Cells 21, 23) | **Exclude** `keras-rl2`, `DQNAgent`, `SequentialMemory`, `Conv2D`, `Permute`, and `TF_USE_LEGACY_KERAS` hacks | `src/viz/renderer.py` & model checkpointing |

### Per-Notebook Critical Findings

1. **`AIE322_Lab4_Frozen_Lake_as_a_Markov_Decision_Process.ipynb`**
   - *Verified content:* Uses `gymnasium` `FrozenLake-v1` (`Discrete(16)` states, `Discrete(4)` actions: `0: LEFT, 1: DOWN, 2: RIGHT, 3: UP`). Defines `MarkovDecisionProcess(num_states, num_actions, dynamics_fn)` with `__verify()` ensuring `len(self.P) == num_states`, `len(self.P[s]) == num_actions`, and `0.99 < sum(t[0] for t in transitions) <= 1`.
   - *Irrelevant/Flaws:* FrozenLake lacks collectibles, step penalties, and wall-bump penalties. Also note a notebook artifact: Cell 25 specifies `is_slippery=False` in code while its saved cell output shows `0.333333...` probabilities from an earlier `is_slippery=True` run.
   - *Missing:* Custom Gridworld dynamics with bitmask state encoding.

2. **`AIE322-Lab5_-_Bellman_Equation.ipynb`**
   - *Verified content:* Explains Bellman optimality equation in deterministic and stochastic MDPs. Implements `bellman_eqn(value, gamma)` on a hardcoded 4-state, 2-action MDP (`np.zeros((4, 2))`, `gamma = 0.9`, 5 fixed iterations).
   - *Irrelevant/Flaws:* Calls `plt.show()` inside every iteration, uses fixed 5 iterations without convergence tolerance `delta`, and does not handle terminal states.
   - *Missing:* Real Gridworld transition table integration and optimal policy extraction.

3. **`AIE322-Lab6_-_DynamicProgramming.ipynb`**
   - *Verified content:* Implements **Iterative Policy Evaluation** (`evaluatePolicy`) and **Policy Iteration** (`improvePolicy` + `np.allclose(currentPolicy, improvedPolicy)` convergence check in Cell 41). Plots 4x4 `sns.heatmap` and L2-norm convergence (`grid_print`).
   - *Important verification:* **Value Iteration is NOT present in Lab 6** (only Policy Evaluation and Policy Iteration). Also, Lab 6 relies on FrozenLake terminal states having zero-reward self-loops (`[(1.0, s, 0, True)]`), so it omits an explicit `if is_terminal` guard when multiplying `discountRate * V[nextState]`. In our custom Gridworld, we **must** multiply `gamma * V[next_state]` by `0.0` when `is_terminal` is `True`.
   - *Dependencies:* `numpy`, `matplotlib`, `seaborn` (reusable); `gymnasium` FrozenLake (replace with custom Gridworld).

4. **`AIE322_Lab1_CartPole_.ipynb`**
   - *Verified content:* Uses `gymnasium` (`CartPole-v1`) and `tensorflow.keras`. Sets `SEED = 42` across `random`, `np.random`, `tf.random`, and `env.reset(seed=SEED)`.
   - *CRITICAL DISTINCTION:* **This notebook does NOT implement REINFORCE or any Policy Gradient algorithm.** `initial_population()` plays 10,000 random episodes, filters trajectories with `score >= 50`, and trains a 5-layer supervised classifier (`Dense(128->256->512->256->128->2)` with `Dropout(0.2)`) via `categorical_crossentropy`. Reusing this architecture or training loop for Gridworld would be technically incorrect and massively overparameterized (~330k parameters for a tiny discrete grid).

5. **`AIE322-Lab2-Atari-SpaceInvaders.ipynb`**
   - *Verified content:* Implements a Dueling CNN **DQN** on `ALE/SpaceInvaders-v5` using `keras-rl2` (`DQNAgent`), `tf-keras`, and `os.environ["TF_USE_LEGACY_KERAS"] = "1"` with a `clone_model` monkey-patch.
   - *CRITICAL DISTINCTION:* `keras-rl2` DQN is a ready-made Deep Q-Network library—**not** from-scratch Tabular Q-Learning and **not** REINFORCE. All CNN layers, `SequentialMemory`, `ale_py`, and `TF_USE_LEGACY_KERAS` dependencies must be excluded to prevent major environment breakage. Only its train-headless / test-visual pattern and checkpoint save/reload check are worth carrying over.

> [!NOTE]
> **What is completely missing from all 5 notebooks:** Tabular **Q-Learning**, **Value Iteration**, and **REINFORCE** (Policy Gradient) are not implemented anywhere in the course labs and must be designed and written completely from scratch by your team.

---

## 4. Recommended Gridworld Design

### Grid Dimensions & Map Recommendation
- **Recommended Grid:** **6x6 single canonical map** (36 spatial cells).
  - *Why 6x6 instead of 4x4 or 10x10?* A 4x4 grid (like FrozenLake) is too small—a random policy solves it frequently, masking differences between Value Iteration, Q-Learning, and REINFORCE. A 10x10 grid with collectibles ($100 \times 4 = 400$ states) slows tabular Q-learning and causes sparse-reward variance in vanilla REINFORCE. **6x6** gives non-trivial corridors, detours for collectibles, and fast CPU training.
- **Single Primary Map + Optional Generalization Check:** Use **one fixed canonical 6x6 map** for all primary comparisons (satisfying *"Use the same game, reward design, and comparable training conditions"*). Optionally include a second 6x6 layout in Discussion/Testing only to verify there is no map-specific overfitting.

### Canonical 6x6 Layout (`0`-indexed `(row, col)`)

```text
Col:   0   1   2   3   4   5
Row 0: S   .   .   X   .   C1
Row 1: .   X   .   X   .   .
Row 2: .   X   .   .   .   .
Row 3: .   .   X   X   .   .
Row 4: .   .   .   X   .   X
Row 5: C0  X   .   .   .   G
```

- **Start `S`:** `(0, 0)`
- **Goal `G`:** `(5, 5)` (terminal state)
- **Fixed Obstacles `X` (8 impassable wall cells):** `(0, 3), (1, 1), (1, 3), (2, 1), (3, 2), (3, 3), (4, 3), (4, 5), (5, 1)` *(verify final 8–9 walls in Issue #3 with BFS connectivity check)*
- **Collectibles `C0, C1` (2 single-use positive rewards):**
  - `C0` at `(5, 0)` (bottom-left detour)
  - `C1` at `(0, 5)` (top-right detour)
- **Pathability Design:** Every free cell is reachable from `(0, 0)`, and agents must trade off a short 0-coin path (~10 steps) against slightly longer coin-gathering paths (1-coin or 2-coin routes) that yield higher cumulative discounted return under $\gamma = 0.99$.

### Reward Design (No Artificial Shaping)
- **Goal reached (`G`):** `+10.0` (terminates episode).
- **Collectible picked up (first visit to `C0` or `C1`):** `+2.0` (plus `-0.1` step cost = `+1.9` net; bit flips `0 -> 1` so it cannot be farmed repeatedly).
- **Obstacle / Wall or Out-of-Bounds Collision:** `-0.5` total for the step (agent remains in its current cell).
- **Normal Step:** `-0.1` (encourages shortest paths and discourages wandering).
- **Why no distance-based shaping?** Adding Manhattan-distance potential shaping makes the shortest path trivially greedy and hides differences between planning (DP), value propagation (Q-Learning), and trajectory credit assignment (REINFORCE). Keeping rewards purely event-based (`step`, `collision`, `collectible`, `goal`) is scientifically fair.

### Transition Model: Deterministic Primary + Optional Stochastic Mode
- **Primary Mode (Default):** **Deterministic** ($p = 1.0$ for the intended direction, or staying in place on wall/boundary collision).
  - *Advantages:* Clean baseline convergence across all three methods; eliminates stochastic variance confounding REINFORCE's high policy-gradient variance.
- **Optional Stochastic Extension (`slip_prob = 0.0` default, configurable to `0.1` or `0.2`):** With probability $1 - \epsilon_{\text{slip}}$ the agent moves in the intended direction; with $\epsilon_{\text{slip}}/2$ each, it slips perpendicular left/right.
  - *Disadvantage of making stochastic the default:* Harder to debug initial Q-Learning/REINFORCE correctness; best saved as an ablation in Discussion if time permits.

### Environment Interface Specification
Matches the Gymnasium philosophy from Labs 1, 2, and 4 while exposing `P` for DP:
- `reset(seed: int | None = None) -> tuple[int, dict]`: Resets agent to `(0, 0)`, collectible mask to `0`, step counter to `0`, returns `(state_id, info)`.
- `step(action: int) -> tuple[int, float, bool, bool, dict]`: Executes `action` $\in \{0, 1, 2, 3\}$; returns `(next_state, reward, terminated, truncated, info)`.
- `get_state() -> int`: Returns current integer state ID $s \in \{0, \dots, 143\}$.
- `is_terminal(state: int | None = None) -> bool`: Returns `True` iff agent is on Goal `G` (truncation at `max_steps=60` sets `truncated=True`, not `terminated=True`).
- `render(mode: str = "ansi" | "rgb_array" | "human")`: Text ASCII render (`ansi`), Matplotlib/NumPy frame (`rgb_array`), or Pygame live window (`human`).
- `get_transition_model() -> dict[int, dict[int, list[tuple[float, int, float, bool]]]]`: Exposes `P[s][a]` in the exact `MarkovDecisionProcess` 4-tuple format from Lab 4: `(prob, next_state, reward, is_terminal)`.

---

## 5. Detailed MDP Specification

Formally, the Gridworld is a finite episodic Markov Decision Process $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$:

1. **State Space $\mathcal{S}$:**
   - Each Markov state is a tuple $(r, c, m)$ where:
     - $r \in \{0, \dots, H-1\}$ is the agent's row ($H = 6$),
     - $c \in \{0, \dots, W-1\}$ is the agent's column ($W = 6$),
     - $m \in \{0, \dots, 2^K - 1\}$ is a $K$-bit bitmask encoding which collectibles have already been collected ($K = 2 \Rightarrow m \in \{0, 1, 2, 3\}$).
   - **Bijective State Indexing:**
     $$s = (r \cdot W + c) \cdot 2^K + m \quad \in \{0, \dots, 143\}$$
   - **Markov Property Proof:** At time $t$, the probability and reward of transitioning to $s_{t+1}$ given action $a_t$ depend **only** on $(r_t, c_t, m_t)$ and $a_t$: whether a collectible at $(r', c')$ still yields `+2.0` is fully captured in bit $i$ of $m_t$, requiring zero trajectory history.

2. **Action Space $\mathcal{A}$:**
   - $\mathcal{A} = \{0: \text{LEFT } (0, -1),\ 1: \text{DOWN } (+1, 0),\ 2: \text{RIGHT } (0, +1),\ 3: \text{UP } (-1, 0)\}$ (matching Lab 4 & Lab 6's exact action encoding).

3. **Transition Dynamics $P(s' \mid s, a)$:**
   - Let $(r, c, m)$ be decoded from $s$, and let $(\Delta r, \Delta c)$ be the delta for action $a$.
   - Candidate cell $(r_{\text{cand}}, c_{\text{cand}}) = (r + \Delta r, c + \Delta c)$.
   - **Collision rule:** If $r_{\text{cand}} \notin [0, H-1]$ or $c_{\text{cand}} \notin [0, W-1]$ or $(r_{\text{cand}}, c_{\text{cand}}) \in \mathcal{X}$ (obstacles), then $(r', c') = (r, c)$ (agent stays put) and `collided = True`.
   - **Movement rule:** Otherwise $(r', c') = (r_{\text{cand}}, c_{\text{cand}})$ and `collided = False`.
   - **Collectible mask update:** If $(r', c') = \text{collectible}_i$ and bit $i$ of $m$ is `0`, then $m' = m \mid (1 \ll i)$ and `collected_now = True`; else $m' = m$ and `collected_now = False`.
   - In deterministic mode, $P(s' \mid s, a) = 1.0$ for $s' = \text{encode}(r', c', m')$. For any terminal state $s$ where $(r, c) = G$, $P(s \mid s, a) = 1.0$ with $r = 0.0$ and `is_terminal = True`.

4. **Reward Function $R(s, a, s')$:**
   $$R(s, a, s') = \begin{cases} 0.0 & \text{if } (r, c) = G \text{ (already terminal)} \\ -0.5 & \text{if collided} \\ +10.0 & \text{if } (r', c') = G \\ +1.9 & \text{if collected\_now } (+2.0 - 0.1) \\ -0.1 & \text{otherwise} \end{cases}$$

5. **Discount Factor & Termination:**
   - $\gamma = 0.99$ (chosen so multi-coin paths retain high discounted value and strictly beat 0-coin paths; e.g., at $\gamma=0.90$, $0.90^{24} \cdot 10 = 0.798 < 0.90^{10} \cdot 10 = 3.49$, which would incentivize skipping coins).
   - **Termination:** `terminated = True` iff $(r', c') = G$.
   - **Truncation:** `truncated = True` iff `step_count >= max_steps` (`max_steps = 60`).

---

## 6. Three Algorithm Implementation Plans

### A. Dynamic Programming — Value Iteration

- **Why Value Iteration over Policy Iteration:** Lab 6 implements Policy Evaluation and Policy Iteration. Implementing **Value Iteration** fills the exact gap left by Lab 6, eliminates the nested inner policy-evaluation loop, guarantees $\gamma$-contraction convergence to $V^*$ in a single Bellman optimality sweep, and aligns directly with Lab 5's Bellman optimality backup.
- **Required Env Info:** Full tabular model `P = env.get_transition_model()`, `num_states = 144`, `num_actions = 4`.
- **Mathematical Equations:**
  - **Bellman Optimality Update (sweep $k \to k+1$):**
    $$V_{k+1}(s) = \max_{a \in \mathcal{A}} \sum_{s'} P(s' \mid s, a) \left[ R(s, a, s') + \gamma \cdot \mathbb{I}(\neg \text{terminal}(s')) \cdot V_k(s') \right]$$
  - **Convergence Criterion:** Stop when $\max_{s \in \mathcal{S}} |V_{k+1}(s) - V_k(s)| < \theta$ ($\theta = 10^{-6}$).
  - **Greedy Policy Extraction:**
    $$Q^*(s, a) = \sum_{s'} P(s' \mid s, a) \left[ R(s, a, s') + \gamma \cdot \mathbb{I}(\neg \text{terminal}(s')) \cdot V^*(s') \right], \qquad \pi^*(s) = \arg\max_{a \in \mathcal{A}} Q^*(s, a)$$
- **Pseudocode:**
  ```text
  Initialize V[s] = 0 for all s in S
  For k = 1 to max_iterations:
      V_next = zeros(num_states)
      For each s in S:
          If env.is_terminal(s): continue
          q_values = []
          For each a in A:
              q_sa = sum(prob * (r + gamma * (0 if term else V[s_next]))
                         for (prob, s_next, r, term) in P[s][a])
              q_values.append(q_sa)
          V_next[s] = max(q_values)
      delta = max(|V_next - V|)
      V = V_next
      If delta < theta: break
  Extract Q[s, a] and greedy policy pi[s] = argmax_a Q[s, a]
  ```
- **Module & Functions (`src/agents/value_iteration.py`):**
  - `ValueIterationAgent`: `solve(P, gamma, theta, max_iterations) -> dict`, `select_action(state) -> int`, `save(path)`, `load(path)`.
- **Testing Strategy:** Verify on a tiny 3x3 deterministic grid with hand-computed $V^*(S)$ and shortest path; confirm `delta < theta` and `V[terminal] == 0.0`.
- **Pitfalls:** Forgetting `(1 - is_terminal)` causes terminal states to accumulate incorrect value if a self-loop has nonzero reward; tie-breaking in `argmax` should be deterministic.

### B. Temporal-Difference — Tabular Q-Learning

- **Why Q-Learning:** Off-policy model-free TD control; directly learns $Q^*(s, a)$ from sampled transitions $(s, a, r, s', \text{terminated})$ without accessing `env.P`.
- **Structure:** NumPy array `Q` of shape `(144, 4)` initialized to `0.0`.
- **Mathematical Equations:**
  - **$\epsilon$-Greedy Action Selection:**
    $$a_t = \begin{cases} \text{UniformRandom}(\mathcal{A}) & \text{with prob } \epsilon_t \\ \arg\max_{a} Q(s_t, a) \text{ (random tie-break)} & \text{with prob } 1 - \epsilon_t \end{cases}$$
  - **TD Target & Update:**
    $$y_t = r_t + \gamma \cdot (1 - \text{terminated}_t) \cdot \max_{a' \in \mathcal{A}} Q(s_{t+1}, a')$$
    $$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ y_t - Q(s_t, a_t) \right]$$
  - **Note on `terminated` vs `truncated`:** Only mask future Q-values when `terminated=True` (Goal reached), **not** when `truncated=True` (max-steps timeout).
- **Pseudocode:**
  ```text
  Initialize Q = zeros(num_states, num_actions), eps = eps_start
  For ep = 1 to num_episodes:
      s, _ = env.reset()
      total_reward = 0
      While not (terminated or truncated):
          a = select_action(s, eps) # epsilon-greedy with random argmax tie-break
          s_next, r, terminated, truncated, _ = env.step(a)
          target = r if terminated else r + gamma * max(Q[s_next])
          Q[s, a] += alpha * (target - Q[s, a])
          s = s_next; total_reward += r
      eps = max(eps_min, eps * eps_decay)
  ```
- **Module & Functions (`src/agents/q_learning.py`):**
  - `QLearningAgent`: `select_action(state, explore=True)`, `update(s, a, r, s_next, terminated)`, `train(env, num_episodes, ...) -> dict`, `get_greedy_policy()`, `save(path)`, `load(path)`.
- **Testing Strategy:** Verify a single TD update numerically against hand-calculated values; verify `explore=False` behaves strictly greedily; assert convergence to optimal return on a 4x4 grid.
- **Pitfalls:** `np.argmax` always returns index `0` (`LEFT`) on ties, causing directional bias; decaying $\epsilon$ too fast traps agent in 0-coin suboptimal paths; masking `truncated` as terminal corrupts boundary state values.

### C. Policy-Based — REINFORCE (Monte Carlo Policy Gradient)

- **Why REINFORCE:** Simplest theoretically sound from-scratch Policy Gradient method; directly optimizes parameterized stochastic policy $\pi_\theta(a \mid s)$ via episodic returns without a separate critic network.
- **Framework Choice — PyTorch (Recommended) vs TensorFlow 2:**
  - *Course context:* Labs 1 & 2 use `tensorflow`, but Lab 2 relies on legacy `tf-keras` / `keras-rl2` workarounds.
  - *Recommendation:* **PyTorch (`torch`)** is strongly recommended for REINFORCE because `torch.distributions.Categorical(probs)` provides native `.sample()` and `.log_prob(a)` with lightweight eager autograd (faster per episode than `tf.GradientTape` on small MLPs). *(Fallback: `tf.GradientTape` with `tf.keras` if PyTorch cannot be installed.)*
- **State Input Representation:**
  - Use a **14-dimensional binary feature vector** $\phi(s) \in \{0, 1\}^{14}$:
    $$\phi(s) = [\underbrace{\text{one\_hot}(r)}_{6},\ \underbrace{\text{one\_hot}(c)}_{6},\ \underbrace{m_0, m_1}_{2}]$$
- **Network Architecture (Lightweight MLP):**
  - `Linear(14, 64) -> ReLU -> Linear(64, 64) -> ReLU -> Linear(64, 4) -> Softmax` (~5,380 parameters total).
- **Mathematical Equations:**
  - **Discounted Return:**
    $$G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k$$
  - **Standardized Return (Variance Reduction):**
    $$\tilde{G}_t = \frac{G_t - \mu_G}{\sigma_G + 10^{-8}}$$
  - **Policy Gradient Loss (Minimized by Adam):**
    $$\mathcal{L}(\theta) = -\sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid \phi(s_t)) \cdot \tilde{G}_t$$
  - **Training vs Evaluation:** Sample $a_t \sim \text{Categorical}(\pi_\theta(\cdot \mid s_t))$ during training; take greedy $a_t = \arg\max_a \pi_\theta(a \mid s_t)$ during held-out evaluation.
- **Pseudocode:**
  ```text
  Initialize policy network pi_theta, Adam(lr=1e-3)
  For ep = 1 to num_episodes:
      s, _ = env.reset()
      log_probs, rewards = [], []
      While not (terminated or truncated):
          probs = pi_theta(encode_state(s))
          dist = Categorical(probs)
          a = dist.sample()
          log_probs.append(dist.log_prob(a))
          s, r, terminated, truncated, _ = env.step(a.item())
          rewards.append(r)
      Compute G_t backward from T-1 to 0
      Normalize G = (G - mean(G)) / (std(G) + 1e-8)
      loss = -sum(lp * g for lp, g in zip(log_probs, G))
      optimizer.zero_grad(); loss.backward()
      clip_grad_norm_(pi_theta.parameters(), max_norm=1.0)
      optimizer.step()
  ```
- **Module & Functions (`src/agents/reinforce.py`):**
  - `PolicyNetwork(nn.Module)`, `encode_state(state_id, H, W, K) -> torch.Tensor`, `REINFORCEAgent` (`select_action(state, deterministic=False)`, `compute_returns(rewards, gamma)`, `train(env, num_episodes, ...)`, `save(path)`, `load(path)`).
- **Testing Strategy:** Verify `encode_state` vector dimensions and sum; verify discounted returns $G_t$ against hand computation; verify gradient flow (`grad is not None`) after 1 episode update.
- **Pitfalls:** Early entropy collapse into wall-bumping or 0-coin local optimum; exploding gradients without `clip_grad_norm_`; single-step episodes where `std(G) == 0`.

---

## 7. Proposed Software Architecture and Directory Tree

```text
advanced-ML/
├── README.md                       # Setup, usage, commands, repo guide (Both)
├── requirements.txt                # Pinned numpy, matplotlib, seaborn, torch, pygame, pytest, pyyaml (Both)
├── configs/
│   └── default.yaml                # Shared grid map, rewards, gamma, max_steps, hyperparams, seeds (Both)
├── docs/
│   ├── mdp_spec.md                 # Formal MDP definition, assumptions, equations (Member 1)
│   ├── CONTRIBUTION_LOG.md         # Detailed per-member task & evidence log (Both)
│   └── figures/                    # State-transition diagram, environment flowchart (Member 1)
├── src/
│   ├── __init__.py
│   ├── env/
│   │   ├── __init__.py
│   │   └── gridworld.py            # GridworldEnv + TransitionModel P[s][a] + ASCII/RGB state (Member 1)
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base.py                 # Minimal BaseAgent interface (select_action, save, load) (Both)
│   │   ├── value_iteration.py      # ValueIterationAgent (Member 1)
│   │   ├── q_learning.py           # QLearningAgent (Member 2)
│   │   └── reinforce.py            # PolicyNetwork + REINFORCEAgent (Member 2)
│   ├── eval/
│   │   ├── __init__.py
│   │   ├── evaluate.py             # Unified held-out evaluation runner (Member 2)
│   │   └── metrics.py              # Aggregation (mean, std, success rate, avg steps, time) (Member 2)
│   ├── viz/
│   │   ├── __init__.py
│   │   ├── plots.py                # Learning curves, V(s) heatmap, policy arrows, bar comparisons (Both)
│   │   └── renderer.py             # Pygame / Matplotlib animated agent rollout demo (Member 1)
│   └── utils/
│       ├── __init__.py
│       ├── config.py               # YAML config loader + config hash (Member 1)
│       └── seeding.py              # Global seed setter (random, numpy, torch) (Member 2)
├── scripts/
│   ├── run_experiments.py          # Train all 3 agents across 5 seeds + save logs/models (Both)
│   └── run_demo.py                 # Load saved agent & visualize live/GIF rollout (Member 1)
├── tests/
│   ├── test_env.py                 # Grid, collisions, collectibles, bitmask, P[s][a] sum=1 (Member 1)
│   ├── test_value_iteration.py     # Bellman optimality & 3x3 sanity test (Member 1)
│   ├── test_q_learning.py          # TD target, epsilon-greedy, terminal vs truncated (Member 2)
│   ├── test_reinforce.py           # State encoding, G_t math, backward pass (Member 2)
│   └── test_pipeline.py            # End-to-end integration test across all 3 agents (Both)
├── results/                        # Generated JSON/CSV metrics, checkpoints, plots
└── report/
    └── AIE322_Report.md            # Report source (compiled to PDF for submission) (Both)
```

---

## 8. Two-Person Responsibility Matrix

| Area | Member 1 | Member 2 | Shared / Review |
| :--- | :--- | :--- | :--- |
| **Design & MDP** | Formal MDP math, state-transition diagram, grid flowchart | Review reward scales & REINFORCE state feature encoding | Finalize `configs/default.yaml` & `BaseAgent` contract |
| **Environment** | `gridworld.py`, `P[s][a]` builder, `test_env.py` | Independent verification tests on `step()` & bitmask | Interface freeze before Milestone 2 |
| **Algorithms** | `value_iteration.py`, `test_value_iteration.py` | `q_learning.py`, `reinforce.py`, `test_q_learning.py`, `test_reinforce.py` | Cross-code-review every PR |
| **Evaluation & Seeding** | Provide DP sweep timing & `V*/pi*` export | `seeding.py`, `evaluate.py`, `metrics.py`, `test_pipeline.py` | Agree on JSON schema & seed split |
| **Visualization** | `renderer.py` (Pygame/replay), $V(s)$ heatmap & policy arrow overlay | Learning curves, comparative bar/box plots | Visual consistency & figure labeling |
| **Report & Presentation** | Report §1, §2, §3(DP), §4(Env/DP); Env/DP slides | Report §3(TD/PG), §4(TD/PG), §5(Metrics/Plots); TD/PG/Eval slides | Report §6, §7, `CONTRIBUTION_LOG.md`, mock Q&A |

### Critical Coordination Gates
1. **Gate 1 (End of Milestone 1):** Freeze `GridworldEnv` API, state indexing `s -> (r, c, mask)`, action encoding `0..3`, `configs/default.yaml`, and `BaseAgent.select_action(state)` signature. **Nothing in Milestone 2 starts until both approve Gate 1.**
2. **Gate 2 (Start of Milestone 3):** Freeze `TrainingHistory` / `EvalResult` JSON schema so DP, Q-Learning, and REINFORCE emit identical evaluation structures into `evaluate.py`.

---

## 9. GitHub Milestones

| Milestone | Title | Target Window | Description | Blocking Dependencies |
| :--- | :--- | :--- | :--- | :--- |
| **M1** | **Project Setup, Design & Gridworld Environment** | Days 1–3 | Repo scaffolding, instructor confirmation on 2-person team, MDP spec, `GridworldEnv`, `P[s][a]`, and unit tests. | None |
| **M2** | **From-Scratch RL Algorithms** | Days 4–8 | Parallel implementation and unit testing of Value Iteration (M1), Q-Learning (M2), and REINFORCE (M2). | **M1** (frozen env & `BaseAgent` interface) |
| **M3** | **Unified Training & Held-Out Evaluation** | Days 9–11 | Seeding utilities, unified evaluation pipeline, multi-seed experiment execution, and raw metric aggregation. | **M2** |
| **M4** | **Visualization & Game Demonstration** | Days 12–13 | Learning curves, value heatmaps, policy arrow maps, comparison charts, and Pygame/GIF agent rollout demo. | **M1**, **M3** (for experimental plots) |
| **M5** | **Written Report, Contribution Log & Submission** | Days 14–16 | Full 7-section report, contribution log, README polish, reproducibility check, and presentation prep. | **M3**, **M4** |

---

## 10. Complete GitHub Issues Backlog

| ID | Issue Title | Milestone | Assignee | Labels | Priority | Depends On |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **#1** | `[Admin] Confirm 2-Student Team Exception & Exact Submission Date with Instructor` | M1 | Both | `admin`, `blocker` | P0-Critical | — |
| **#2** | `[Setup] Initialize Repository Structure, Dependencies & Config Template` | M1 | Member 1 | `setup`, `infra` | P0-Critical | — |
| **#3** | `[Design] Specify Gridworld MDP, Reward Structure & Visual Diagrams` | M1 | Member 1 | `design`, `docs` | P0-Critical | #2 |
| **#4** | `[Environment] Implement GridworldEnv Core Interface & Transition Model P` | M1 | Member 1 | `environment`, `core` | P0-Critical | #2, #3 |
| **#5** | `[Testing] Write Unit Tests for GridworldEnv & MDP Verification` | M1 | Member 1 | `testing`, `environment` | P0-Critical | #4 |
| **#6** | `[Architecture] Define BaseAgent Contract & Experiment Result Schema` | M1 | Both | `architecture`, `core` | P0-Critical | #4 |
| **#7** | `[DP] Implement Value Iteration Agent from Scratch` | M2 | Member 1 | `algorithm`, `dp` | P0-Critical | #5, #6 |
| **#8** | `[TD] Implement Tabular Q-Learning Agent from Scratch` | M2 | Member 2 | `algorithm`, `td` | P0-Critical | #5, #6 |
| **#9** | `[Policy Gradient] Implement REINFORCE Agent & Policy MLP from Scratch` | M2 | Member 2 | `algorithm`, `policy-gradient` | P0-Critical | #5, #6 |
| **#10** | `[Testing] Write Algorithm Unit Tests (VI, Q-Learning, REINFORCE)` | M2 | Both | `testing`, `algorithm` | P1-High | #7, #8, #9 |
| **#11** | `[Eval] Implement Reproducible Seeding & Held-Out Evaluation Pipeline` | M3 | Member 2 | `evaluation`, `infra` | P0-Critical | #6 |
| **#12** | `[Experiments] Run Multi-Seed Training, Tuning & Benchmark Comparison` | M3 | Both | `experiments`, `evaluation` | P0-Critical | #10, #11 |
| **#13** | `[Viz] Implement Training Curves, Value Heatmaps & Policy Arrow Plots` | M4 | Both | `visualization` | P1-High | #12 |
| **#14** | `[Viz] Build Interactive / Recorded Gridworld Agent Rollout Demo` | M4 | Member 1 | `visualization`, `demo` | P1-High | #4, #12 |
| **#15** | `[Testing] End-to-End Integration & Reproducibility Audit` | M5 | Both | `testing`, `integration` | P1-High | #12, #13, #14 |
| **#16** | `[Docs] Write 7-Section Final Report & Compile Labeled Figures` | M5 | Both | `docs`, `report` | P0-Critical | #12, #13 |
| **#17** | `[Docs] Finalize README, Contribution Log & Presentation Slides` | M5 | Both | `docs`, `admin` | P1-High | #15, #16 |

---

## 11. Full Copy-Ready Markdown for Every Issue

### Issue #1: `[Admin] Confirm 2-Student Team Exception & Exact Submission Date with Instructor`
```markdown
## Description
The official project PDF (`Fall 2026 AIE322 Advanced Machine Learning Project.pdf`) specifies a team size of 5 members (Pages 1 & 4) and lists a deadline of `12-Dec-2025` (Page 4). Because our team has 2 members and this is Fall 2026, we must confirm both constraints in writing before development advances.

## Objective
Obtain explicit instructor confirmation on the 2-member team approval and official Fall 2026 deadline/rubric expectations.

## Scope of Work
- Draft and send inquiry to the AIE322 course instructor/TA.
- Document the instructor's response in `docs/CONTRIBUTION_LOG.md`.

## Implementation Tasks
- [ ] Email/message instructor regarding 2-student team exception.
- [ ] Confirm official submission date and presentation format.
- [ ] Record confirmation summary in project docs.

## Acceptance Criteria
- Written confirmation obtained and logged in `docs/CONTRIBUTION_LOG.md`.

## Expected Output / Files
- `docs/CONTRIBUTION_LOG.md` (policy note section)

## Dependencies
- None

## Suggested Assignee
Both (Member 1 & Member 2)

## Labels
`admin`, `blocker`

## Priority
P0-Critical
```

### Issue #2: `[Setup] Initialize Repository Structure, Dependencies & Config Template`
```markdown
## Description
Establish the clean repository directory structure, pinned Python dependencies, `.gitignore`, and centralized YAML experiment configuration (`configs/default.yaml`).

## Objective
Ensure both team members work in identical Python environments with shared configuration constants.

## Scope of Work
- Create directories (`src/`, `tests/`, `configs/`, `docs/`, `scripts/`, `results/`, `report/`).
- Pin dependencies (`numpy`, `matplotlib`, `seaborn`, `torch`, `pygame`, `pyyaml`, `pytest`).
- Create `configs/default.yaml` and `src/utils/config.py`.

## Implementation Tasks
- [ ] Create directory layout with `__init__.py` markers.
- [ ] Write `requirements.txt` and `.gitignore` (ignore `__pycache__`, `.venv/`, large binaries).
- [ ] Draft `configs/default.yaml` with grid dimensions, coordinates, rewards, `gamma=0.99`, `max_steps=60`, and placeholder hyperparameter blocks.
- [ ] Implement `src/utils/config.py` to load YAML and compute a config hash.

## Acceptance Criteria
- `pip install -r requirements.txt` succeeds in a fresh virtual environment.
- `pytest` runs cleanly (0 errors).

## Expected Output / Files
- `requirements.txt`, `.gitignore`, `configs/default.yaml`, `src/utils/config.py`

## Dependencies
- None

## Suggested Assignee
Member 1

## Labels
`setup`, `infra`

## Priority
P0-Critical
```

### Issue #3: `[Design] Specify Gridworld MDP, Reward Structure & Visual Diagrams`
```markdown
## Description
Document the formal MDP specification $(S, A, P, R, \gamma)$ for our 6x6 Gridworld with fixed obstacles and 2 single-use collectibles, plus the state-transition diagram and environment logic flowchart required by Rubric Section 1.

## Objective
Produce mathematically rigorous MDP documentation and diagrams before writing environment code.

## Scope of Work
- Write `docs/mdp_spec.md` covering state tuple `(row, col, mask)`, index mapping `0..143`, action encoding `0..3` (matching Lab 4), transition rules, rewards, termination vs truncation, and Markov property justification.
- Draw grid layout map, state-transition diagram (showing Start, Obstacles, Collectibles, Goal), and `step()` logic flowchart.

## Implementation Tasks
- [ ] Verify 6x6 map connectivity and path lengths for 0, 1, and 2 collectibles.
- [ ] Document mathematical formulas for $S, A, P, R, \gamma=0.99$ in `docs/mdp_spec.md`.
- [ ] Export high-resolution grid map, state-transition illustration, and flowchart to `docs/figures/`.
- [ ] Review specification jointly with Member 2 (verify REINFORCE feature encoding compatibility).

## Acceptance Criteria
- Both members sign off on `docs/mdp_spec.md`.
- Diagrams clearly depict obstacles, collectibles, goal, and terminal transitions.

## Expected Output / Files
- `docs/mdp_spec.md`, `docs/figures/grid_layout.png`, `docs/figures/state_transition.png`, `docs/figures/env_flowchart.png`

## Dependencies
- #2

## Suggested Assignee
Member 1 (reviewed by Member 2)

## Labels
`design`, `docs`

## Priority
P0-Critical
```

### Issue #4: `[Environment] Implement GridworldEnv Core Interface & Transition Model P`
```markdown
## Description
Implement the custom 6x6 Gridworld environment in Python with a clean Gymnasium-style interaction API (`reset`, `step`, `get_state`, `is_terminal`, `render`) and an explicit transition table `P[s][a]` compatible with Lab 4's `MarkovDecisionProcess` format.

## Objective
Provide a single shared environment class used identically by Value Iteration (via `P`), Q-Learning (via `reset`/`step`), and REINFORCE (via `reset`/`step`).

## Scope of Work
- Implement `GridworldEnv` in `src/env/gridworld.py`.
- Implement state encode/decode helpers `(r, c, mask) <-> state_id`.
- Build complete `P[s][a]` lookup table `(prob, next_state, reward, is_terminal)` and verify probability sums.

## Implementation Tasks
- [ ] Implement `reset(seed=None)`, `step(action)`, `get_state()`, `is_terminal(state=None)`.
- [ ] Implement wall/boundary collision (`-0.5`, stay in cell), normal step (`-0.1`), single-use collectible pickup (`+1.9` net, bitmask flip), and Goal (`+10.0`, `terminated=True`).
- [ ] Implement `max_steps` truncation (`truncated=True`, `terminated=False`).
- [ ] Implement `build_transition_model()` returning `P[s][a]` and include Lab 4-style sanity assertion (`sum(probs) == 1.0`).
- [ ] Add basic `render(mode="ansi")` text printout.

## Acceptance Criteria
- `GridworldEnv` runs complete episodes with random actions without errors.
- `P[s][a]` contains valid probabilities summing to `1.0` for all 144 states x 4 actions.
- All code includes clear docstrings and inline comments (Rubric 2.4).

## Expected Output / Files
- `src/env/gridworld.py`

## Dependencies
- #2, #3

## Suggested Assignee
Member 1

## Labels
`environment`, `core`

## Priority
P0-Critical
```

### Issue #5: `[Testing] Write Unit Tests for GridworldEnv & MDP Verification`
```markdown
## Description
Create comprehensive unit tests validating every rule of `GridworldEnv` and its transition dynamics table `P`.

## Objective
Guarantee zero environment bugs before any RL agents are trained on it.

## Scope of Work
- Test state encode/decode bijection for all 144 states.
- Test boundary bouncing, obstacle collisions, non-repeating collectible rewards, goal termination, and step-limit truncation.
- Cross-check `step()` outcomes against `P[s][a]` for every reachable `(s, a)`.

## Implementation Tasks
- [ ] Write `tests/test_env.py` using `pytest`.
- [ ] Verify collectibles only award `+2.0` once per episode (stepping back yields `-0.1`).
- [ ] Verify `P[s][a]` consistency with `env.step(a)` across all non-terminal states.
- [ ] Verify `reset()` restores start state `(0, 0, 0)` and clears collectible mask.

## Acceptance Criteria
- `pytest tests/test_env.py` passes 100% with zero skipped assertions.

## Expected Output / Files
- `tests/test_env.py`

## Dependencies
- #4

## Suggested Assignee
Member 1 (reviewed by Member 2)

## Labels
`testing`, `environment`

## Priority
P0-Critical
```

### Issue #6: `[Architecture] Define BaseAgent Contract & Experiment Result Schema`
```markdown
## Description
Define the minimal shared agent interface and JSON/CSV output schema so all three algorithms plug seamlessly into the unified evaluation and plotting scripts.

## Objective
Eliminate integration mismatches between Member 1's DP agent and Member 2's Q-Learning/REINFORCE agents.

## Scope of Work
- Define `BaseAgent` in `src/agents/base.py` (`select_action`, `save`, `load`).
- Document `TrainingHistory` and `EvalResult` dataclasses/dictionaries in `src/eval/metrics.py`.

## Implementation Tasks
- [ ] Implement `BaseAgent` abstract interface in `src/agents/base.py`.
- [ ] Define standardized training log keys (`episode_rewards`, `episode_steps`, `episode_success`, `train_time_sec`) and DP convergence keys (`deltas`, `iterations`, `train_time_sec`).
- [ ] Define `EvalResult` schema (`mean_reward`, `std_reward`, `success_rate`, `mean_steps`, `mean_collectibles`, `mean_collisions`).

## Acceptance Criteria
- Both members review and approve `BaseAgent` and schema definitions via PR.

## Expected Output / Files
- `src/agents/base.py`, `src/eval/metrics.py`

## Dependencies
- #4

## Suggested Assignee
Both

## Labels
`architecture`, `core`

## Priority
P0-Critical
```

### Issue #7: `[DP] Implement Value Iteration Agent from Scratch`
```markdown
## Description
Implement tabular Value Iteration from scratch using NumPy and `env.get_transition_model()` (`P[s][a]`), adapting the Bellman update concepts from Labs 5 & 6 and adding explicit terminal-state masking.

## Objective
Compute the exact optimal state-value function $V^*(s)$, action-value function $Q^*(s, a)$, and deterministic optimal policy $\pi^*(s)$ as the planning benchmark.

## Scope of Work
- Implement `ValueIterationAgent` in `src/agents/value_iteration.py`.
- Track Bellman residual `delta` per iteration and total wall-clock runtime.

## Implementation Tasks
- [ ] Implement Bellman optimality sweep over all states and actions with `(1 - is_terminal)` guard.
- [ ] Stop on `max(|V_next - V|) < theta` (`theta = 1e-6`) or `max_iterations`.
- [ ] Implement `extract_policy()` computing $Q^*(s, a)$ and greedy $\pi^*(s)$.
- [ ] Implement `select_action(state)`, `save(path)`, and `load(path)` conforming to `BaseAgent`.

## Acceptance Criteria
- Converges smoothly on the 6x6 Gridworld in `< 1` second.
- Extracted policy reaches Goal `G` with 100% success rate and collects both coins.

## Expected Output / Files
- `src/agents/value_iteration.py`

## Dependencies
- #5, #6

## Suggested Assignee
Member 1

## Labels
`algorithm`, `dp`

## Priority
P0-Critical
```

### Issue #8: `[TD] Implement Tabular Q-Learning Agent from Scratch`
```markdown
## Description
Implement off-policy tabular Q-Learning from scratch in NumPy, learning purely through `env.reset()` and `env.step()` interaction with $\epsilon$-greedy exploration and decay.

## Objective
Train a model-free TD agent on the Gridworld without accessing `env.P`.

## Scope of Work
- Implement `QLearningAgent` in `src/agents/q_learning.py`.
- Support random tie-breaking in greedy action selection and proper `terminated` vs `truncated` masking.

## Implementation Tasks
- [ ] Initialize `Q` table of shape `(num_states, num_actions)` to zeros.
- [ ] Implement $\epsilon$-greedy `select_action(state, explore=True)` with uniform random tie-breaking on `max(Q[s])`.
- [ ] Implement TD update: `target = r if terminated else r + gamma * np.max(Q[s_next])`.
- [ ] Implement episodic training loop with exponential $\epsilon$-decay (`eps_start=1.0 -> eps_min=0.05`) logging reward, steps, and success per episode.
- [ ] Implement `save(path)` and `load(path)`.

## Acceptance Criteria
- Agent never reads `env.P`.
- Reaches Goal consistently (`>95%` eval success) after training on the 6x6 Gridworld.

## Expected Output / Files
- `src/agents/q_learning.py`

## Dependencies
- #5, #6

## Suggested Assignee
Member 2

## Labels
`algorithm`, `td`

## Priority
P0-Critical
```

### Issue #9: `[Policy Gradient] Implement REINFORCE Agent & Policy MLP from Scratch`
```markdown
## Description
Implement Monte Carlo Policy Gradient (REINFORCE) from scratch using PyTorch (`nn.Module`, `Categorical`, `Adam`) with a 14-dimensional structured binary state encoding (`one_hot(row) + one_hot(col) + collectible_bits`) and a lightweight 2-hidden-layer MLP (`14 -> 64 -> 64 -> 4`).

## Objective
Train a policy-based RL agent directly optimizing $\pi_\theta(a \mid s)$ from episodic discounted returns.

## Scope of Work
- Implement `encode_state()`, `PolicyNetwork`, and `REINFORCEAgent` in `src/agents/reinforce.py`.
- Support discounted returns $G_t$, episode return normalization, gradient clipping, and deterministic (`argmax`) evaluation mode.

## Implementation Tasks
- [ ] Implement `encode_state(state_id)` converting `(r, c, mask)` into a 14-dim float tensor.
- [ ] Build `PolicyNetwork` (`14 -> 64 -> ReLU -> 64 -> ReLU -> 4 -> Softmax`).
- [ ] Implement `select_action(state, deterministic=False)` returning `(action, log_prob)` during training and `argmax` during evaluation.
- [ ] Implement backward `compute_returns(rewards, gamma)` and standardized `G_t` policy gradient update with `clip_grad_norm_(..., 1.0)`.
- [ ] Implement `save(path)` and `load(path)`.

## Acceptance Criteria
- No external RL libraries (`keras-rl2`, `stable-baselines3`, etc.) used.
- Policy converges cleanly over training episodes and achieves strong greedy evaluation performance.

## Expected Output / Files
- `src/agents/reinforce.py`

## Dependencies
- #5, #6

## Suggested Assignee
Member 2

## Labels
`algorithm`, `policy-gradient`

## Priority
P0-Critical
```

### Issue #10: `[Testing] Write Algorithm Unit Tests (VI, Q-Learning, REINFORCE)`
```markdown
## Description
Write dedicated unit tests for all three RL algorithms verifying mathematical update correctness, edge cases, and toy-grid sanity convergence.

## Objective
Catch subtle mathematical bugs (e.g., terminal bootstrapping, argmax tie bias, return discounting errors) early.

## Scope of Work
- `tests/test_value_iteration.py` (Member 1)
- `tests/test_q_learning.py` (Member 2)
- `tests/test_reinforce.py` (Member 2)

## Implementation Tasks
- [ ] Test Value Iteration on a 3x3 grid with known exact $V^*(0,0)$ and verify `V[terminal] == 0`.
- [ ] Test Q-Learning single-step update math for both `terminated=True` and `truncated=True`, plus save/load parity.
- [ ] Test REINFORCE `encode_state` shape/values, hand-calculated $G_t$ for a 3-step trajectory, and non-zero parameter gradients after `.backward()`.

## Acceptance Criteria
- `pytest tests/` passes 100% across all test files.

## Expected Output / Files
- `tests/test_value_iteration.py`, `tests/test_q_learning.py`, `tests/test_reinforce.py`

## Dependencies
- #7, #8, #9

## Suggested Assignee
Both (Member 1 for VI tests; Member 2 for TD/PG tests)

## Labels
`testing`, `algorithm`

## Priority
P1-High
```

### Issue #11: `[Eval] Implement Reproducible Seeding & Held-Out Evaluation Pipeline`
```markdown
## Description
Implement global RNG seed management (`random`, `numpy`, `torch`) and a unified held-out evaluation runner that tests any `BaseAgent` over identical evaluation episodes not used during training or model selection.

## Objective
Guarantee scientifically fair, reproducible evaluation across Value Iteration, Q-Learning, and REINFORCE (Rubric 3.1–3.3).

## Scope of Work
- Implement `set_global_seed(seed)` in `src/utils/seeding.py`.
- Implement `evaluate_agent(agent, env, eval_seeds)` in `src/eval/evaluate.py` and summary stats in `src/eval/metrics.py`.

## Implementation Tasks
- [ ] Implement `set_global_seed(seed)` covering `random`, `np.random`, and `torch`.
- [ ] Implement `evaluate_agent()` running `N=100` deterministic evaluation episodes per trained agent using disjoint `eval_seeds` (`10000..10099`).
- [ ] Compute `mean ± std` for total reward, success rate, steps to goal (over successful runs and all runs), collectibles gathered, and obstacle collisions.

## Acceptance Criteria
- Re-running `evaluate_agent()` with identical model and eval seeds produces bit-for-bit identical metrics.

## Expected Output / Files
- `src/utils/seeding.py`, `src/eval/evaluate.py`, `src/eval/metrics.py`

## Dependencies
- #6

## Suggested Assignee
Member 2

## Labels
`evaluation`, `infra`

## Priority
P0-Critical
```

### Issue #12: `[Experiments] Run Multi-Seed Training, Tuning & Benchmark Comparison`
```markdown
## Description
Build `scripts/run_experiments.py` to train Value Iteration, Q-Learning, and REINFORCE across 5 independent random seeds, measure wall-clock training time, evaluate on 100 held-out episodes per seed, and export structured JSON/CSV results.

## Objective
Generate verified, reproducible experimental data for comparative analysis and reporting (Rubric 3.2–3.4).

## Scope of Work
- Tune hyperparameters on validation seed `0` if needed, then run final benchmark across 5 training seeds (`42, 43, 44, 45, 46`).
- Save per-seed training logs, checkpoints, and aggregated summary tables.

## Implementation Tasks
- [ ] Implement `scripts/run_experiments.py` reading `configs/default.yaml`.
- [ ] Run Value Iteration (timed over 5 repeats for wall-clock stats) and Q-Learning & REINFORCE across 5 seeds.
- [ ] Export `results/training_curves.json`, `results/eval_per_seed.csv`, and `results/comparison_summary.csv`.

## Acceptance Criteria
- All logs, saved model weights, and summary tables exist under `results/` with config hash metadata.
- No hardcoded or manually edited numbers in CSV outputs.

## Expected Output / Files
- `scripts/run_experiments.py`, `results/comparison_summary.csv`, `results/eval_per_seed.csv`, `results/training_curves.json`

## Dependencies
- #10, #11

## Suggested Assignee
Both

## Labels
`experiments`, `evaluation`

## Priority
P0-Critical
```

### Issue #13: `[Viz] Implement Training Curves, Value Heatmaps & Policy Arrow Plots`
```markdown
## Description
Create publication-quality Matplotlib/Seaborn plots directly from `results/` JSON/CSV files and saved DP/Q-Learning models, reusing and extending Lab 6's `grid_print` heatmap approach.

## Objective
Produce all labeled, high-DPI figures required for Report §5 and the final presentation (Rubric 2.5, 3.4).

## Scope of Work
- Learning curves (mean ± std shaded band across 5 seeds for Q-Learning & REINFORCE, with Value Iteration optimal return shown as a horizontal dashed reference line).
- Success rate vs. episodes plot and Value Iteration Bellman residual (`delta`) convergence plot.
- 6x6 $V^*(s)$ / $\max_a Q(s, a)$ heatmaps with greedy policy arrows (for initial mask `00` and post-coin masks).
- Comparative multi-metric bar chart with error bars (`mean ± std`).

## Implementation Tasks
- [ ] Implement plotting functions in `src/viz/plots.py`.
- [ ] Generate all figures at 300 DPI with clear titles, axis labels, legends, and units.
- [ ] Save figures to `results/figures/` and inspect every chart visually.

## Acceptance Criteria
- Every figure renders cleanly with legible labels and matches `results/comparison_summary.csv`.

## Expected Output / Files
- `src/viz/plots.py`, `results/figures/*.png`

## Dependencies
- #12

## Suggested Assignee
Both (Member 1 for heatmaps/arrows/DP plots; Member 2 for learning curves & comparison bars)

## Labels
`visualization`

## Priority
P1-High
```

### Issue #14: `[Viz] Build Interactive / Recorded Gridworld Agent Rollout Demo`
```markdown
## Description
Implement a visual 2D Gridworld renderer (Pygame window + Matplotlib GIF/frame fallback) and CLI script `scripts/run_demo.py` to visually demonstrate learned agent behavior step-by-step for the presentation (Rubric 2.5).

## Objective
Provide an intuitive live game visualization showing Start, Obstacles, Collectibles disappearing upon pickup, Goal, and current step/reward HUD.

## Scope of Work
- Implement `GridworldRenderer` in `src/viz/renderer.py`.
- Implement `scripts/run_demo.py --agent [vi|q_learning|reinforce]`.

## Implementation Tasks
- [ ] Build Pygame renderer drawing grid tiles, walls, coins, agent sprite/circle, goal, and text HUD (step, reward, coins).
- [ ] Add headless Matplotlib/Pillow GIF export fallback so demos also run on servers without a display.
- [ ] Test live playback with trained VI, Q-Learning, and REINFORCE checkpoints.

## Acceptance Criteria
- Running `python scripts/run_demo.py --agent reinforce` replays a full episode smoothly and exports an optional GIF.

## Expected Output / Files
- `src/viz/renderer.py`, `scripts/run_demo.py`, `results/figures/demo_*.gif`

## Dependencies
- #4, #12

## Suggested Assignee
Member 1

## Labels
`visualization`, `demo`

## Priority
P1-High
```

### Issue #15: `[Testing] End-to-End Integration & Reproducibility Audit`
```markdown
## Description
Add a fast end-to-end integration test (`tests/test_pipeline.py`) and verify that cloning the repo from scratch and following `README.md` reproduces all tests, experiments, and plots cleanly.

## Objective
Ensure zero broken imports, missing paths, or undocumented steps before final submission.

## Scope of Work
- Write `tests/test_pipeline.py` running a miniature 10-episode train+eval smoke test for VI, Q-Learning, and REINFORCE.
- Perform a clean-environment reproducibility check.

## Implementation Tasks
- [ ] Implement `tests/test_pipeline.py`.
- [ ] Run full `pytest` suite and confirm 100% pass.
- [ ] Execute `scripts/run_experiments.py` and `src/viz/plots.py` from a clean working directory.

## Acceptance Criteria
- All unit and integration tests pass; `run_experiments.py` reproduces expected CSV/JSON outputs cleanly.

## Expected Output / Files
- `tests/test_pipeline.py`

## Dependencies
- #12, #13, #14

## Suggested Assignee
Both

## Labels
`testing`, `integration`

## Priority
P1-High
```

### Issue #16: `[Docs] Write 7-Section Final Report & Compile Labeled Figures`
```markdown
## Description
Author the complete written report strictly adhering to the 7 sections required in the official PDF (Page 3), embedding labeled tables, equations, hyperparameters, experimental results, and critical discussion.

## Objective
Deliver a publication-grade academic report satisfying Rubric Sections 1, 3, 4, and Discussion.

## Scope of Work
- Draft `report/AIE322_Report.md` (and export to `report/AIE322_Report.pdf`) covering all 7 mandatory sections.
- Cross-verify every number and figure reference against `results/`.

## Implementation Tasks
- [ ] Write Sections 1 & 2 (Objective, Game, MDP design, diagrams) — Member 1.
- [ ] Write Section 3 (DP, Q-Learning, REINFORCE equations & details) — M1 (DP) & M2 (TD/PG).
- [ ] Write Section 4 (Module structure, hyperparameters, method-specific differences) — Both.
- [ ] Write Section 5 (Eval protocol, tables, plots, winner analysis) — Member 2 lead.
- [ ] Write Section 6 (Limitations, challenges, reward/state/hyperparam impact, references) — Both.
- [ ] Write Section 7 (Team Contribution Table) — Both.
- [ ] Compile PDF and check figure captions, table numbering, and formatting.

## Acceptance Criteria
- All 7 mandatory PDF sections present; zero fabricated numbers; every figure/table numbered and cited in prose.

## Expected Output / Files
- `report/AIE322_Report.md`, `report/AIE322_Report.pdf`

## Dependencies
- #12, #13

## Suggested Assignee
Both

## Labels
`docs`, `report`

## Priority
P0-Critical
```

### Issue #17: `[Docs] Finalize README, Contribution Log & Presentation Slides`
```markdown
## Description
Complete project documentation (`README.md`, `docs/CONTRIBUTION_LOG.md`), prepare presentation slides, and conduct a joint Q&A dry run so both members can explain the entire system (Rubric Section 5 & Discussion).

## Objective
Ensure complete submission deliverables (Deliverables 1–4 on PDF Page 4) and readiness for individual questioning.

## Scope of Work
- Polish `README.md` with installation, test, experiment, and demo instructions.
- Populate `docs/CONTRIBUTION_LOG.md` with exact commits, files, figures, and report sections per member.
- Create presentation slides and rehearse cross-component Q&A.

## Implementation Tasks
- [ ] Update `README.md` with exact CLI commands and repo map.
- [ ] Finalize `docs/CONTRIBUTION_LOG.md` backed by `git log` evidence.
- [ ] Prepare slides covering MDP, 3 algorithms, demo, results, and limitations.
- [ ] Hold 30-min mock Q&A where Member 1 explains TD/PG and Member 2 explains MDP/DP.

## Acceptance Criteria
- All 4 official PDF deliverables verified complete; both members pass internal mock Q&A.

## Expected Output / Files
- `README.md`, `docs/CONTRIBUTION_LOG.md`, `docs/presentation_slides.pdf`

## Dependencies
- #15, #16

## Suggested Assignee
Both

## Labels
`docs`, `admin`

## Priority
P1-High
```

---

## 12. Labels and GitHub Workflow

### Recommended GitHub Labels
| Label | Hex Color | Purpose |
| :--- | :--- | :--- |
| `environment` | `#0E8A16` | Gridworld environment & MDP transitions |
| `dp` | `#1D76DB` | Value Iteration / Dynamic Programming |
| `td` | `#5319E7` | Tabular Q-Learning |
| `policy-gradient` | `#D93F0B` | REINFORCE & PyTorch policy network |
| `evaluation` | `#FBCA04` | Seeding, eval runner, metrics |
| `visualization` | `#006B75` | Plots, heatmaps, Pygame/GIF demo |
| `testing` | `#BFD4F2` | `pytest` unit & integration tests |
| `docs` | `#0075CA` | MDP spec, README, Report, Contribution Log |
| `experiments` | `#C2E0C6` | Multi-seed training & benchmark runs |
| `blocker` | `#B60205` | Blocking admin/architecture tasks |
| `P0-Critical` / `P1-High` | `#E11D48` / `#F59E0B` | Priority tracking |

### Branch & Commit Conventions
- **Branch Naming:** `<type>/<issue-num>-<short-slug>` (e.g., `feat/4-gridworld-env`, `feat/8-q-learning`, `test/10-algo-tests`, `docs/16-final-report`).
- **Commit Messages (Conventional Commits):**
  - `feat(env): implement GridworldEnv step and P[s][a] builder (#4)`
  - `test(td): verify Q-learning terminal vs truncated target (#10)`
  - `docs(report): add evaluation protocol and comparison table (#16)`

### Pull Request Template (`.github/pull_request_template.md`)
```markdown
## Linked Issue
Closes #<issue_number>

## Summary of Changes
- ...

## Verification Performed
- [ ] `pytest` passes locally (`pytest -v`)
- [ ] Code includes clear docstrings and comments (Rubric 2.4)
- [ ] No unintended edits to `configs/default.yaml` or shared interfaces

## Reviewer Notes
- Tag `@teammate` for review before merging to `main`.
```

### Issue Template (`.github/ISSUE_TEMPLATE/task.md`)
```markdown
---
name: Project Task
about: Standard AIE322 RL project task
labels: ''
---
## Objective
...
## Scope & Implementation Tasks
- [ ] ...
## Acceptance Criteria
- ...
## Dependencies
- Blocked by #...
```

### Two-Person Git Workflow
1. **Protect `main`:** Neither member pushes directly to `main`.
2. **Branch per Issue:** Pull latest `main` -> `git checkout -b feat/X-slug`.
3. **Small PRs + Peer Review:** Open PR referencing `Closes #X`. The *other* member reviews for correctness, comments, and tests, then **Squash & Merge** (keeping `git log` clean for the Contribution Log).

---

## 13. Sequential Implementation Roadmap

```text
Phase 1 (Days 1-3): Setup, Design & Env [Sequential Foundation]
  #1 (Admin) --> #2 (Repo/Config) --> #3 (MDP Spec) --> #4 (GridworldEnv) --> #5 (Env Tests)
                                                                 |
                                                                 v
                                                         #6 (BaseAgent + Schema) [GATE 1]
                                                                 |
Phase 2 (Days 4-8): Algorithms [PARALLEL TRACKS] <---------------+
  Track A (M1): #7 (Value Iteration) ----------------------+
  Track B (M2): #8 (Q-Learning) --> #9 (REINFORCE) --------+--> #10 (Algo Unit Tests)
                                                           |
Phase 3 (Days 9-11): Eval & Experiments                    v
  #11 (Seeding & Eval Pipeline, M2) --> #12 (Multi-Seed Experiments, Both) [GATE 2]
                                                           |
Phase 4 (Days 12-13): Visualization [PARALLEL TRACKS] <----+
  Track A (M1): #14 (Pygame/GIF Rollout Demo) -------------+
  Track B (Both): #13 (Plots, Heatmaps, Policy Arrows) ----+
                                                           v
Phase 5 (Days 14-16): Integration, Report & Defense
  #15 (Reproducibility Audit) --> #16 (7-Section Report) --> #17 (README, Contrib Log, Slides)
```

- **Parallelizable Work:**
  - Once **Gate 1 (`#5` + `#6`)** passes, Member 1 builds Value Iteration (`#7`) completely in parallel with Member 2 building Q-Learning (`#8`) and REINFORCE (`#9`), while Member 2 also scaffolds `evaluate.py` (`#11`).
  - Once `#12` produces `results/`, Member 1 builds the interactive demo (`#14`) in parallel with plotting (`#13`) and drafting Report §§1–3.
- **Definition of Done (DoD) per Phase:** Code merged via reviewed PR, `pytest` green, artifacts saved to exact directory, and `CONTRIBUTION_LOG.md` updated.

---

## 14. Experimental Design and Evaluation Plan

### Shared Environment & Fair Conditions
All three agents run on the exact same `configs/default.yaml`:
- **Map:** 6x6 canonical Gridworld (walls, 2 collectibles, 1 goal).
- **Rewards:** Goal `+10.0`, Collectible `+2.0` (once), Collision `-0.5`, Step `-0.1`.
- **Discount & Horizon:** $\gamma = 0.99$, `max_steps = 60`.
- **Method-Specific Differences (Explicitly Stated per Rubric 2.3):**
  - **Value Iteration (Model-Based DP):** Plans offline using exact `P[s][a]` sweeps; does not sample episodes during training. Report DP **iterations/sweeps** and **wall-clock solve time** separately from sample-based **episodes/env steps**—**never** plot DP iterations on the same x-axis as RL episodes (instead, plot DP's optimal return as a horizontal reference ceiling on episode learning curves).
  - **Q-Learning (Model-Free TD):** Tabular online interaction (`3,000` training episodes per seed, $\alpha = 0.1$, $\epsilon: 1.0 \to 0.05$ decay `0.998`).
  - **REINFORCE (Model-Free Policy Gradient):** Episodic Monte Carlo gradient updates (`3,000` training episodes per seed—matching Q-Learning's sample budget; Adam `lr = 1e-3`, 2x64 ReLU MLP, standardized returns, `grad_clip = 1.0`).

### Random Seeds & Held-Out Evaluation Protocol (Rubric 3.1–3.3)
- **Training Seeds (5 independent runs):** `[42, 43, 44, 45, 46]` (Value Iteration timed 5 times for runtime stats).
- **Held-Out Evaluation Episodes:** `100` deterministic episodes per trained seed (`eval_seeds = 10000..10099`), strictly separate from training and hyperparameter tuning (tuning done beforehand on seed `0` only).
- **Primary Metrics (Reported as Mean ± SD across 5 seeds):**
  1. **Average Total Episode Reward**
  2. **Goal-Reaching Success Rate (%)**
  3. **Average Steps to Goal**
  4. **Average Collectibles Gathered** (out of `2.0`)
  5. **Convergence Behavior** (DP Bellman error $\delta$ vs sweep; Q-Learning & REINFORCE rolling 50-episode training reward & success rate vs episode)
  6. **Computational Efficiency:** Wall-clock training time (seconds) + total environment interactions (`env.step` calls) or Bellman backups.
- **Storage Format:** `results/training_curves.json`, `results/eval_per_seed.csv`, and `results/comparison_summary.csv`.
- **Required Plots:**
  1. *Learning Curves:* Rolling mean reward ± 1 SD across 5 seeds (Q-Learning vs REINFORCE + dashed VI optimal ceiling).
  2. *Success Rate Curve:* Rolling success rate vs training episodes (Q-Learning vs REINFORCE).
  3. *DP Convergence:* Bellman residual $\log_{10}(\delta)$ vs Value Iteration sweep.
  4. *Gridworld Heatmaps & Policy Maps:* 6x6 $V^*(s)$ and $\max_a Q(s, a)$ heatmaps with overlaid directional arrows $\pi(s)$ for mask `00` (initial) and `11` (post-collectibles).
  5. *Comparative Bar/Box Plot:* Eval Reward, Success Rate, Steps to Goal, and Training Time across all 3 methods.

---

## 15. Final Report Structure

Strictly matches the **7 mandatory sections** on Page 3 of the official PDF:

| Report Section | Required Content | Required Figures / Tables | Implementation Evidence | Owner |
| :--- | :--- | :--- | :--- | :--- |
| **1. Project objective and game description** | Problem statement, choice of Gridworld, game rules, why 3 RL paradigms are compared | **Fig 1:** 6x6 Gridworld map diagram | `README.md`, `docs/mdp_spec.md` | Member 1 |
| **2. State, action, transition, reward, and termination design** | Formal $(S, A, P, R, \gamma)$, collectible bitmask Markovian proof, termination vs truncation, assumptions | **Fig 2:** State-transition diagram & env flowchart; **Table 1:** Reward schedule | `src/env/gridworld.py`, `test_env.py` | Member 1 |
| **3. Algorithm descriptions and key update equations** | Bellman optimality (VI), TD target & $\epsilon$-greedy (Q-Learning), Monte Carlo policy gradient & MLP features (REINFORCE), plus brief contrast with Lab 6 PI | Equations (1)–(6); **Table 2:** Algorithmic taxonomy (Model-based vs Model-free, On vs Off-policy) | `src/agents/*.py` | M1 (VI), M2 (TD/PG) |
| **4. Implementation structure and training setup, including hyperparameters** | Repo architecture, module responsibilities, shared config, hyperparameters, explicit note on DP sweeps vs RL episodes | **Fig 3:** Module dependency diagram; **Table 3:** Hyperparameter & environment configuration | `configs/default.yaml`, `src/` tree | Both |
| **5. Evaluation protocol, results tables/plots, and comparative analysis** | Held-out eval setup (5 seeds x 100 episodes), quantitative comparisons, best-method justification backed by data | **Table 4:** Mean ± SD metrics comparison; **Figs 4–8:** Learning curves, success curves, DP $\delta$, heatmaps + arrows, comparison chart | `results/*.csv`, `results/*.json`, `src/viz/plots.py` | Member 2 lead + Both |
| **6. Challenges, limitations, conclusion, and references** | Reward/discount ($\gamma=0.99$) sensitivity, REINFORCE variance, state-space scaling, deterministic vs stochastic discussion, Lab/textbook citations | Optional sensitivity/ablation mini-table | `results/` logs & observations | Both |
| **7. Team contribution table identifying each member's specific work** | Clear breakdown of Member 1 & Member 2 tasks + evidence (modules, tests, figures, report sections) + note on instructor-approved 2-student team | **Table 5:** Team Contribution Matrix | `docs/CONTRIBUTION_LOG.md`, `git log` | Both |

---

## 16. Risk Analysis

| Risk | Technical Impact | Practical Mitigation |
| :--- | :--- | :--- |
| **1. State-space explosion** | Adding too many collectibles ($2^K$) or large grids explodes tabular Q/DP memory and training time. | Cap at **6x6 grid with $K=2$ collectibles** ($|S| = 144$ states). |
| **2. Incorrect transition probabilities** | Bugs in `P[s][a]` cause Value Iteration to learn impossible shortcuts or fail Lab 4 `__verify()`. | Unit-test `sum(probs) == 1.0` and assert every `P[s][a]` outcome matches `env.step(a)` (`#5`). |
| **3. Inconsistent reward design / farming** | Stepping repeatedly on a collectible farms infinite reward; low $\gamma$ causes agents to skip coins. | Use bitmask `collected_mask` for one-time pickup and set $\gamma = 0.99$ (`goal=+10`, `coin=+2`, `step=-0.1`). |
| **4. REINFORCE instability / variance** | High-variance Monte Carlo returns stall learning or collapse softmax entropy prematurely. | Use 14-dim one-hot state features, standardized returns $\tilde{G}_t$, `lr=1e-3`, and `clip_grad_norm_(1.0)`. |
| **5. Exploration problems** | Fast $\epsilon$ decay traps Q-Learning in the 0-coin suboptimal path; slow decay fails to converge by 3,000 eps. | Use smooth exponential decay ($\epsilon: 1.0 \to 0.05$) and random `argmax` tie-breaking. |
| **6. Q-Learning convergence / truncation bug** | Treating `max_steps` timeouts as terminal (`0` future value) underestimates states near `max_steps`. | Strictly separate `terminated` (Goal reached -> mask bootstrap) from `truncated` (timeout -> do **not** mask bootstrap). |
| **7. Unfair algorithm comparison** | Comparing DP sweeps directly against RL episodes or testing on training trajectories biases conclusions. | Keep DP sweeps separate from 3,000-episode RL budgets; evaluate all 3 on the same 100 held-out eval seeds. |
| **8. Random seed inconsistencies** | Unseeded `random`/`numpy`/`torch` or unseeded `env.reset()` produces non-reproducible results. | Centralize `set_global_seed()` across all RNGs (`#11`) and pass explicit seeds to `env.reset(seed=...)`. |
| **9. Interface mismatches** | Member 1 and Member 2 use incompatible state formats, action IDs, or output log keys. | Freeze `BaseAgent`, `0..3` action map, and `EvalResult` schema at **Gate 1 (`#6`)** before Milestone 2. |
| **10. Excessive visualization overhead** | Rendering Pygame/Matplotlib frames inside training loops slows 3,000-episode runs. | Follow Lab 2's pattern: train headless (`render_mode=None`), render only during demo/eval (`#14`). |
| **11. Limited development time (2 vs 5 team)** | Two students doing a 5-person rubric can get bogged down in overengineering. | Keep architecture lean (tabular VI, tabular Q-Learning, 2-layer REINFORCE MLP, single 6x6 map) and get instructor confirmation immediately (`#1`). |

---

## 17. Recommended First Five Actions to Start the Project

1. **Send Issue #1 to Instructor Today:** Request written confirmation for your **2-student team** (noting the PDF's 5-member rule) and verify the exact **Fall 2026 submission deadline** (flagging the `12-Dec-2025` date in the PDF).
2. **Configure GitHub Project Board:** Create the **5 Milestones (`M1`–`M5`)**, **Labels**, **PR/Issue templates**, and copy **Issues #1–#17** into your repository.
3. **Bootstrap Repo (`#2`):** Member 1 initializes the directory skeleton, `requirements.txt` (excluding `keras-rl2`), and `configs/default.yaml` on branch `setup/2-repo-init`.
4. **Lock MDP Spec & Diagrams (`#3`):** Member 1 drafts `docs/mdp_spec.md` and verifies the 6x6 map coordinates, rewards, and $\gamma=0.99$ math with Member 2.
5. **Implement & Freeze `GridworldEnv` + `BaseAgent` (`#4`, `#5`, `#6`):** Complete and unit-test `GridworldEnv` and merge the `BaseAgent` + `EvalResult` schema so both members can split cleanly into parallel **Milestone 2** algorithm development.
