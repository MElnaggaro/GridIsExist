# GridIsExist: Design, Implementation, Comparative Analysis, and Held-Out Robustness of Dynamic Programming, Tabular Q-Learning, and Policy-Gradient Reinforcement Learning on a Custom 6×6 Gridworld

**Alamein International University — Faculty of Computer Science & Engineering**  
**Course:** AIE322 — Advanced Machine Learning  
**Project Repository:** `GridIsExist`  
**Date:** December 2026  

| Team Member | Student Name | Student ID | Primary Ownership & Modules |
| :--- | :--- | :---: | :--- |
| **Member 1** | **Mohammed Ayman** | `23101455` | Environment & Formal MDP (`src/env/gridworld.py`, `docs/mdp_spec.md`), Dynamic Programming (`src/agents/value_iteration.py`), Bonus Robustness (`src/env/variants.py`, `scripts/run_bonus_robustness.py`), Pygame RL Studio (`src/gui/`), Integration, Report & Presentation |
| **Member 2** | **Jana Hegazy** | `23101377` | Tabular Q-Learning (`src/agents/q_learning.py`, `tests/test_q_learning.py`), PyTorch REINFORCE (`src/agents/reinforce.py`, `tests/test_reinforce.py`), Unified Seeding, Evaluation & Plotting Pipeline (`src/utils/seeding.py`, `src/eval/`, `src/viz/plots.py`, `scripts/run_experiments.py`), Experimental Analysis |

---

## 1. Introduction, Project Objectives, and Game Description

### 1.1 Motivation and Project Objectives

Reinforcement Learning (RL) studies sequential decision-making under uncertainty, where an autonomous agent interacts with an environment to maximize expected cumulative discounted reward. Across the RL literature, solution methods divide into three foundational paradigms:

1. **Model-Based Dynamic Programming (DP):** computes exact optimal value functions and policies when the Markov Decision Process (MDP) transition kernel $P(s', r \mid s, a)$ is explicitly known.
2. **Model-Free Value-Based Temporal-Difference (TD) Learning:** estimates action-value functions $Q(s, a)$ directly from sampled transitions $(s_t, a_t, r_t, s_{t+1})$ via bootstrapping without accessing $P$.
3. **Model-Free Policy-Based Learning (Policy Gradient):** parameterizes a stochastic policy $\pi_\theta(a \mid s)$ with a differentiable function approximator (neural network) and optimizes $\theta$ directly via gradient ascent on expected episodic return.

The primary objective of **GridIsExist** is to design a non-trivial, self-contained 2D Gridworld game in Python from scratch, formulate it rigorously as a finite-horizon Markov Decision Process, implement one representative algorithm from each of the three paradigms **entirely from scratch** (**Value Iteration**, **Tabular Q-Learning**, and **Monte Carlo REINFORCE**), and evaluate them fairly under an identical environment, reward structure, and held-out multi-seed protocol. Furthermore, to complete the **Optional Advanced Bonus Challenge (Section 6, up to 5 points)**, we freeze all three trained policies—with **zero retraining, fine-tuning, or re-planning**—and systematically benchmark their robustness across three isolated, single-factor unseen variants (starting-state distribution shift, stochastic transition slip, and reduced collectible reward schedule). Finally, we deliver an interactive native **Pygame RL Studio** (`src/gui/`) uniting human play, frozen-agent visualization, live 60-FPS training, and benchmark figure inspection.

### 1.2 The 6×6 Gridworld Game

The custom game takes place on a zero-indexed **6×6 2D grid** with row coordinates $r \in \{0, 1, 2, 3, 4, 5\}$ (top-to-bottom) and column coordinates $c \in \{0, 1, 2, 3, 4, 5\}$ (left-to-right):

```text
     col 0  col 1  col 2  col 3  col 4  col 5
row 0:  S     .      .      X      .     C1
row 1:  .     X      .      X      .      .
row 2:  .     X      .      .      .      .
row 3:  .     .      X      X      .      .
row 4:  .     .      .      X      .      X
row 5:  C0    X      .      .      .      G
```

The map incorporates four distinct spatial mechanics designed to create meaningful exploration and credit-assignment trade-offs:

- **Start Cell `S` at `(0, 0)`:** initial agent location upon `reset()` in the canonical game.
- **Terminal Goal `G` at `(5, 5)`:** absorbing target endpoint yielding `+10.0` reward and terminating the episode (`terminated = True`).
- **Nine Fixed Impassable Obstacles `X`:** located at `(0,3), (1,1), (1,3), (2,1), (3,2), (3,3), (4,3), (4,5), (5,1)`. Attempting to move into an obstacle or outside the `6×6` boundary leaves the agent at its current cell and incurs a collision penalty (`-0.5`).
- **Two Single-Use Collectibles `C0` at `(5, 0)` and `C1` at `(0, 5)`:** each awards `+2.0` **only the first time** it is entered during an episode; revisiting an already collected tile incurs the standard normal movement cost (`-0.1`).

Breadth-First Search (BFS) connectivity checks (`is_connected()` and `is_goal_reachable()`) confirm that all **27 walkable cells** form a single connected component. Strategically, the map admits three distinct corridor solutions from `(0, 0)`:

1. **Direct Goal Path (`S -> G` via central corridor):** 10 steps, 0 collectibles, undiscounted return $+10.0 + 9(-0.1) = +9.10$.
2. **Southern Collectible Path (`S -> C0 -> G`):** 12 steps, 1 collectible (`C0`), undiscounted return $+2.0 + 10.0 + 10(-0.1) = +11.00$.
3. **Full Detour (`S -> C0 -> C1 -> G`):** 24 steps, 2 collectibles (`C0`, `C1`), undiscounted return $+2.0 + 2.0 + 10.0 + 21(-0.1) = +11.90$, which is **suboptimal under discounting ($\gamma = 0.99$)** because delaying the `+10.0` goal reward by 12 extra steps reduces its discounted value below the `+2.0` gain of `C1`.

![Interactive Pygame RL Studio — Arena & Play View](../results/figures/gui_studio_preview.png)
*Figure 1: The interactive native Pygame RL Studio (`python scripts/run_gui.py`), displaying live Q-Learning policy arrows, value heatmap overlay, breadcrumb trajectory, state action-value bars, official Bonus variants, and batch evaluation telemetry.*

---

## 2. State, Action, Transition, Reward, and Termination Design

### 2.1 Formal MDP Definition

The environment (`src/env/gridworld.py`) is modeled as a finite-horizon Markov Decision Process $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma, H)$ with discount factor $\gamma = 0.99$ and episode step horizon $H = 60$.

#### State Space $\mathcal{S}$ and the Markov Property
Because collectibles `C0` and `C1` grant their `+2.0` bonus only once per episode, encoding the state solely as grid position $(r, c)$ would violate the Markov property: the reward upon entering `(5, 0)` or `(0, 5)` would depend on the historical trajectory $S_0, \dots, S_{t-1}$. To make transitions and rewards strictly functions of $(s_t, a_t)$ alone, we augment position with a 2-bit bitmask `collected_mask` $m \in \{0, 1, 2, 3\}$:

$$s = (r, c, m) \in \{0,\dots,5\} \times \{0,\dots,5\} \times \{0, 1, 2, 3\}, \qquad |\mathcal{S}| = 6 \times 6 \times 4 = 144$$

where bit 0 ($m \ \& \ 1$) indicates whether `C0` has been collected and bit 1 ($(m \gg 1) \ \& \ 1$) indicates whether `C1` has been collected. Every 3-tuple maps bijectively to an integer `state_id` $\in \{0, \dots, 143\}$:

$$\text{encode\_state}(r, c, m) = (6r + c) \times 4 + m, \qquad m = s \bmod 4,\quad c = \lfloor s / 4 \rfloor \bmod 6,\quad r = \lfloor s / 24 \rfloor$$

Of the 144 formal state IDs, **36** correspond to impassable obstacle coordinates ($9 \times 4$), **4** represent unreachable pre-pickup states on collectible coordinates (`(5,0,00)`, `(5,0,10)`, `(0,5,00)`, `(0,5,01)`), and **104** states are reachable from initial state `0 = (0, 0, 0)`.

#### Action Space $\mathcal{A}$
Four discrete cardinal movement actions are available in every state:

| Action ID | Symbolic Constant | Coordinate Delta $(\Delta r, \Delta c)$ | Semantic Movement |
| :---: | :---: | :---: | :--- |
| `0` | `LEFT` | `(0, -1)` | Move one column west |
| `1` | `DOWN` | `(+1, 0)` | Move one row south |
| `2` | `RIGHT` | `(0, +1)` | Move one column east |
| `3` | `UP` | `(-1, 0)` | Move one row north |

#### Transition Dynamics $P(s' \mid s, a)$ and Reward Function $R(s, a, s')$
In the canonical environment, transitions are deterministic ($P(s' \mid s, a) \in \{0, 1\}$). Given $s = (r, c, m)$ and candidate cell $(r', c') = (r + \Delta r, c + \Delta c)$, outcomes follow a **mutually exclusive reward convention** (event rewards replace the `-0.1` step cost rather than stacking with it):

| Outcome Condition | Next State $s'$ | Immediate Reward $r$ | `terminated` |
| :--- | :--- | :---: | :---: |
| Absorbing Goal $(r, c) = (5, 5)$ | $(5, 5, m)$ | `0.0` | `True` |
| Out-of-bounds or $(r', c') \in \text{OBSTACLES}$ | $(r, c, m)$ (stays in place) | **`-0.5`** (`collision_reward`) | `False` |
| Entering Goal $(r', c') = (5, 5)$ | $(5, 5, m)$ | **`+10.0`** (`goal_reward`) | `True` |
| First-time visit to $C_i$ (bit $i$ of $m$ is `0`) | $(r', c', m \mid 2^i)$ | **`+2.0`** (`collectible_reward`) | `False` |
| Normal move (empty cell, `S`, or collected $C_i$) | $(r', c', m)$ | **`-0.1`** (`step_reward`) | `False` |

Both `GridworldEnv.step(action)` and `GridworldEnv.build_transition_model()` invoke the exact same pure kernel `_compute_transition(state_id, action)`, guaranteeing zero discrepancy between model-based planning and model-free rollouts.

#### Termination vs. Time-Limit Truncation
Following the Gymnasium 5-tuple contract `(next_state, reward, terminated, truncated, info)`:

- **`terminated = True`:** triggered exclusively when entering `(5, 5)`. Future value beyond a terminal state is strictly zero (no bootstrapping).
- **`truncated = True`:** triggered when `step_count >= max_steps` (`60`) **and** `not terminated` (reaching `(5, 5)` on step `60` counts as `terminated = True, truncated = False`). Because truncation reflects an external horizon cutoff rather than an absorbing MDP terminal state, Q-Learning still bootstraps $\gamma \max_{a'} Q(s', a')$ on truncated steps, and evaluation metrics count **only** `terminated == True` episodes toward `success_rate`.

### 2.2 Collectible-Mask State-Transition Diagram and Environment Logic

```mermaid
stateDiagram-v2
    [*] --> Mask00 : reset() -> (0,0,00)
    Mask00 --> Mask00 : Move (-0.1) / Collision (-0.5)
    Mask00 --> Mask01 : Enter C0 at (5,0) (+2.0)
    Mask00 --> Mask10 : Enter C1 at (0,5) (+2.0)
    Mask00 --> Goal : Enter G at (5,5) (+10.0)
    Mask01 --> Mask01 : Move or revisit C0 (-0.1) / Collision (-0.5)
    Mask01 --> Mask11 : Enter C1 at (0,5) (+2.0)
    Mask01 --> Goal : Enter G at (5,5) (+10.0)
    Mask10 --> Mask10 : Move or revisit C1 (-0.1) / Collision (-0.5)
    Mask10 --> Mask11 : Enter C0 at (5,0) (+2.0)
    Mask10 --> Goal : Enter G at (5,5) (+10.0)
    Mask11 --> Mask11 : Move or revisit C0/C1 (-0.1) / Collision (-0.5)
    Mask11 --> Goal : Enter G at (5,5) (+10.0)
    Goal --> [*] : terminated = True
```

```mermaid
flowchart LR
    A["step(a)"] --> B{"Done?"}
    B -- Yes --> C["Return (s, 0.0, term, trunc)"]
    B -- No --> D["t <- t + 1; (r',c') = (r+dr, c+dc)"]
    D --> E{"Wall / OOB?"}
    E -- Yes --> F["Stay (r,c,m), r = -0.5"]
    E -- No --> G{"Goal (5,5)?"}
    G -- Yes --> H["Move, r = +10.0, term = True"]
    G -- No --> I{"New C_i?"}
    I -- Yes --> J["m' = m | 2^i, r = +2.0"]
    I -- No --> K["Move, r = -0.1"]
    F --> L{"!term & t >= 60?"}
    J --> L
    K --> L
    L -- Yes --> M["trunc = True"]
    H --> N["Return 5-tuple"]
    M --> N
    L -- No --> N
```

---

## 3. Implementation of the Three RL Algorithms

All three agents are implemented from scratch in `src/agents/` without external RL libraries (no Stable-Baselines3, RLlib, or Gym wrappers).

### 3.1 Dynamic Programming: Synchronous Value Iteration (`src/agents/value_iteration.py`)

Value Iteration is a **model-based** planning algorithm that computes the optimal state-value function $V^*(s)$ by iteratively applying the Bellman optimality operator across all $s \in \mathcal{S}$ using the explicit transition dictionary `P[s][a] = [(prob, next_state, reward, is_terminal), ...]`:

$$Q_{k}(s, a) = \sum_{(p, s', r, \text{term}) \in P[s][a]} p \cdot \Big[ r + \gamma (1 - \mathbb{I}_{\text{term}}) V_{k-1}(s') \Big]$$

$$V_{k}(s) = \max_{a \in \mathcal{A}} Q_{k}(s, a), \qquad \Delta_k = \max_{s \in \mathcal{S}} \big| V_k(s) - V_{k-1}(s) \big|$$

Iteration halts once the Bellman residual satisfies $\Delta_k < \theta$ ($\theta = 10^{-6}$), after which the deterministic greedy policy is extracted as $\pi^*(s) = \arg\max_{a \in \mathcal{A}} Q^*(s, a)$. Multiplying the bootstrap term by $(1 - \mathbb{I}_{\text{term}})$ guarantees that transitions entering `(5, 5)` never bootstrap future value.

```text
Algorithm 1: Synchronous Value Iteration
Input: Transition table P, discount gamma = 0.99, threshold theta = 1e-6
Initialize V[0..143] <- 0.0
repeat k = 1, 2, ...:
    for s = 0 to 143:
        for a = 0 to 3:
            Q[s, a] <- sum_{(p, s', r, term) in P[s][a]} p * (r + gamma * (0 if term else V[s']))
        V_new[s] <- max_a Q[s, a]
    delta <- max_s |V_new[s] - V[s]|
    V <- V_new
until delta < theta
pi[s] <- argmax_a Q[s, a] for all s
return V, Q, pi
```

### 3.2 Model-Free Temporal-Difference: Tabular Q-Learning (`src/agents/q_learning.py`)

Tabular Q-Learning learns the optimal action-value table $Q \in \mathbb{R}^{144 \times 4}$ **exclusively through online interaction** via `env.reset()` and `env.step(a)`, never accessing `env.P` (enforced by a dedicated `_NoPEnv` unit-test guard that raises `AssertionError` if `.P` is read). Actions during training are selected via $\varepsilon$-greedy exploration with **uniform random tie-breaking** among maximal actions to eliminate index-0 (`LEFT`) bias:

$$a_t = \begin{cases} \text{Uniform}(\mathcal{A}) & \text{with probability } \varepsilon_{ep} \\ \text{Uniform}\big(\arg\max_{a} Q(s_t, a)\big) & \text{with probability } 1 - \varepsilon_{ep} \end{cases}$$

After observing $(r_t, s_{t+1}, \text{terminated}, \text{truncated})$, the off-policy TD(0) update is applied:

$$y_t = \begin{cases} r_t & \text{if } \text{terminated} = \text{True} \\ r_t + \gamma \max_{a' \in \mathcal{A}} Q(s_{t+1}, a') & \text{otherwise (including } \text{truncated} = \text{True)} \end{cases}$$

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \big( y_t - Q(s_t, a_t) \big)$$

At the end of each episode, exploration decays exponentially: $\varepsilon \leftarrow \max(\varepsilon_{\min}, \varepsilon \cdot \varepsilon_{\text{decay}})$.

```text
Algorithm 2: Tabular Q-Learning
Input: Env (reset/step only), alpha = 0.1, gamma = 0.99, eps_start = 1.0, eps_min = 0.05, eps_decay = 0.998
Initialize Q[0..143, 0..3] <- 0.0, eps <- eps_start
for episode = 1 to N_episodes:
    s, _ <- env.reset()
    repeat:
        a <- random action w.p. eps else uniform choice from argmax_a Q[s, a]
        s', r, terminated, truncated, info <- env.step(a)
        target <- r if terminated else r + gamma * max_{a'} Q[s', a']
        Q[s, a] <- Q[s, a] + alpha * (target - Q[s, a])
        s <- s'
    until terminated or truncated
    eps <- max(eps_min, eps * eps_decay)
return Q
```

### 3.3 Policy-Based Learning: Monte Carlo REINFORCE (`src/agents/reinforce.py`)

REINFORCE directly parameterizes a stochastic policy $\pi_\theta(a \mid s)$ using a PyTorch Multi-Layer Perceptron (`PolicyNetwork`) without maintaining a value table.

- **14-Dimensional State Feature Vector (`encode_state(state_id)`):** decodes `state_id` into $(r, c, m)$ and constructs $x(s) \in \{0, 1\}^{14}$ consisting of a 6-dim one-hot row vector (`x[0:6]`), a 6-dim one-hot column vector (`x[6:12]`), and 2 binary collectible flags (`x[12] = m & 1`, `x[13] = (m >> 1) & 1`).
- **Network Architecture (`14 -> 64 -> 64 -> 4`):** two hidden `nn.Linear` layers of width 64 with `ReLU` activations outputting 4 unnormalized action logits $z_\theta(s) \in \mathbb{R}^4$, wrapped in `torch.distributions.Categorical(logits=z)` so $\pi_\theta(a \mid s) = \text{softmax}(z_\theta(s))_a$.
- **Monte Carlo Returns and Scale-Only Normalization:** given an episode trajectory $(s_0, a_0, r_0, \dots, s_{T-1}, a_{T-1}, r_{T-1})$ ending on `terminated or truncated`, exact discounted returns are computed backward in $O(T)$:

$$G_t = \sum_{k=0}^{T-t-1} \gamma^k r_{t+k}, \qquad \tilde{G}_t = \begin{cases} G_t & \text{if } T \le 1 \text{ or } \sigma_G < 10^{-8} \\ \dfrac{G_t}{\sigma_G + 10^{-8}} & \text{otherwise} \end{cases}$$

Crucially, returns are **scaled by $\sigma_G$ without subtracting the within-episode mean $\mu_G$**. As analyzed in Section 6.2, subtracting $\mu_G$ inside a successful all-positive trajectory assigns *negative* weights to the first half of optimal actions, causing greedy `argmax` cycles.

- **Policy Gradient Objective & Clipping:** parameters are updated via `Adam` ($\text{lr} = 10^{-3}$) after clipping the global gradient $\ell_2$-norm to `max_norm = 1.0`:

$$\mathcal{L}(\theta) = -\sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) \cdot \tilde{G}_t$$

During evaluation, gradients are disabled (`torch.no_grad()`) and greedy actions are selected deterministically via $a = \arg\max_a z_\theta(s)_a$.

```text
Algorithm 3: Monte Carlo REINFORCE (PyTorch)
Input: PolicyNetwork pi_theta (14->64->64->4), Adam(lr = 1e-3), gamma = 0.99, max_grad_norm = 1.0
for episode = 1 to N_episodes:
    Generate full trajectory (s_0, a_0, r_0, ..., s_{T-1}, a_{T-1}, r_{T-1}) by sampling a_t ~ Categorical(logits(s_t))
    G <- 0; for t = T-1 down to 0: G <- r_t + gamma * G; returns[t] <- G
    if T > 1 and std(returns) >= 1e-8: returns <- returns / (std(returns) + 1e-8)
    loss <- -sum_{t=0}^{T-1} log pi_theta(a_t | s_t) * returns[t]
    optimizer.zero_grad(); loss.backward()
    clip_grad_norm_(pi_theta.parameters(), max_norm = 1.0); optimizer.step()
return pi_theta
```

### 3.4 Paradigm Comparison Across Implemented Methods

| Attribute | Value Iteration | Tabular Q-Learning | REINFORCE |
| :--- | :--- | :--- | :--- |
| **RL Paradigm** | Model-based Dynamic Programming | Model-free off-policy TD(0) | Model-free on-policy Monte Carlo PG |
| **Requires `env.P`?** | **Yes** (sweeps all 144 states) | **No** (`reset()` / `step()` only) | **No** (`reset()` / `step()` only) |
| **Representation** | Tabular $V \in \mathbb{R}^{144}, Q \in \mathbb{R}^{144 \times 4}$ | Tabular $Q \in \mathbb{R}^{144 \times 4}$ | PyTorch MLP ($14 \to 64 \to 64 \to 4$, 5,188 params) |
| **Update Granularity** | Full synchronous state-space sweep | Every single environment step | End of each complete episode |
| **Exploration** | None needed (exact full-table backup) | $\varepsilon$-greedy ($1.0 \to 0.05$, decay $0.998$) | On-policy `Categorical` sampling |

---

## 4. Implementation Structure, Pygame Studio, and Experimental Setup

### 4.1 Repository Architecture and Verification Suite

The codebase is organized into decoupled packages verified by **71 automated `pytest` tests**:

- `src/env/`: `gridworld.py` (canonical 144-state MDP, `RewardConfig`, transition verifier, ASCII renderer) and `variants.py` (`VariantGridworldEnv` defining the 3 single-factor unseen bonus variants with exact interface compatibility).
- `src/agents/`: `value_iteration.py`, `q_learning.py`, and `reinforce.py`, each exposing a consistent `select_action`, `save`, `load`, and standalone CLI entry point (`python -m src.agents.<name>`).
- `src/utils/seeding.py`: `set_global_seed(seed)` seeding `PYTHONHASHSEED`, Python `random`, NumPy, and PyTorch deterministic kernels, plus `assert_disjoint_seeds()` enforcing zero train/eval seed overlap.
- `src/eval/`: `evaluate.py` (unified greedy policy wrapper `make_policy_fn` and rollout evaluator `evaluate_policy`) and `metrics.py` (rolling averages, episodes-to-90%-success, CSV IO, multi-seed aggregation).
- `src/viz/plots.py`: automated 300-DPI Matplotlib figure generator building all 10 benchmark & bonus figures strictly from saved disk artifacts in `results/`.
- `src/gui/`: native **Pygame RL Studio** (`app.py`, `theme.py`) providing interactive human/AI play, frozen bonus variant testing, live wall editing, 60-FPS live training curves, and an embedded results/figures browser.
- `scripts/`: `run_experiments.py` (canonical multi-seed benchmark + `verify_outputs()`), `run_bonus_robustness.py` (strictly frozen Section 6 Bonus benchmark), `run_gui.py`, and `build_pdfs.py`.

### 4.2 Hyperparameter Configuration and Evaluation Protocol

All canonical experiments share the exact configuration recorded in `results/config.json`, while Section 6 Bonus evaluation metadata is recorded in `results/bonus_config.json`:

| Component | Parameter | Value | Notes |
| :--- | :--- | :--- | :--- |
| **Shared MDP** | Grid / Horizon / $\gamma$ | `6×6` (144 states), `max_steps = 60`, $\gamma = 0.99$ | Identical across all 3 algorithms & all bonus variants |
| **Shared Rewards** | Goal / Collectible / Step / Collision | `+10.0` / `+2.0` / `-0.1` / `-0.5` | Mutually exclusive step outcome rule |
| **Seeding Split** | Train / Canonical Eval / Bonus Eval | Train: `42..46` · Eval: `10000..10099` · Bonus: `20000..20099` | Strictly pairwise disjoint (`assert_disjoint_seeds`) |
| **Value Iteration** | Threshold $\theta$ / Timing Repeats | $\theta = 10^{-6}$, `max_iter = 10000`, `20` timed runs | 1 warm-up discarded; deterministic across 5 seed slots |
| **Q-Learning** | Episodes / $\alpha$ / $\varepsilon$ Schedule | `3000` eps, $\alpha = 0.10$, $\varepsilon: 1.0 \to 0.05$ ($\times 0.998$/ep) | Greedy `argmax` during held-out evaluation |
| **REINFORCE** | Episodes / Optimizer / MLP / Clip | `3000` eps, Adam $\text{lr}=10^{-3}$, `[64, 64]`, `clip = 1.0` | Scale-only return normalization; `argmax` eval |

**Note on Deterministic Evaluation Variance:** Because the canonical Gridworld has a fixed map and deterministic transitions, any deterministic greedy policy produces the exact same trajectory across all 100 evaluation episodes (`n_unique_trajectories = 1`, within-run `std_reward = 0.0`). We never treat repeated deterministic rollouts as independent samples; all reported $\pm$ standard deviations and 95% confidence intervals measure variability across the **5 independent training seeds** (using Student-$t$ critical value $t_{0.975, \text{df}=4} = 2.7764$), supplemented by pooled 500-episode confidence intervals on stochastic bonus variants.

---

## 5. Evaluation Results and Comparative Analysis

### 5.1 Quantitative Comparison on the Canonical 6×6 Gridworld

Table 1 reports the aggregated metrics from `results/comparison_summary.csv`, and Table 2 lists every individual run from `results/eval_per_seed.csv`.

**Table 1: Aggregated Canonical Performance Summary (`results/comparison_summary.csv`)**

| Algorithm | Runs | Eval Mean Reward | Eval Success Rate | Mean Episode Length | Collectibles Collected | Collisions / Ep | Training Time (s) | Episodes to 90% Rolling Success |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Value Iteration** | 1 (DP) | **`11.00 ± 0.00`** | **`100.0% ± 0.0%`** | `12.0 ± 0.0` | `1.00 ± 0.00` | `0.00 ± 0.00` | **`0.0055 ± 0.000`** *(19 iters)* | `n/a` *(exact planner)* |
| **Tabular Q-Learning** | 5 seeds | **`11.00 ± 0.00`** | **`100.0% ± 0.0%`** | `12.0 ± 0.0` | `1.00 ± 0.00` | `0.00 ± 0.00` | `0.6368 ± 0.0086` | `266.8 ± 21.6` *(5/5 seeds)* |
| **REINFORCE** | 5 seeds | `9.48 ± 0.85` | **`100.0% ± 0.0%`** | **`10.4 ± 0.9`** | `0.20 ± 0.45` | `0.00 ± 0.00` | `33.0169 ± 7.0781` | **`217.8 ± 25.5`** *(5/5 seeds)* |

**Table 2: Per-Seed Held-Out Evaluation Breakdown (`results/eval_per_seed.csv`, 100 Episodes/Model on Seeds `10000..10099`)**

| Algorithm | Train Seed | Eval Reward | Success Rate | Steps | Collectibles | Collisions | Train Time (s) | Episodes to 90% Success |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `value_iteration` | — *(19 iters, residual 0.0)* | `11.00` | `1.00` | `12.0` | `1.0` | `0.0` | `0.00545` | — |
| `q_learning` | `42` | `11.00` | `1.00` | `12.0` | `1.0` | `0.0` | `0.6337` | `262` |
| `q_learning` | `43` | `11.00` | `1.00` | `12.0` | `1.0` | `0.0` | `0.6440` | `270` |
| `q_learning` | `44` | `11.00` | `1.00` | `12.0` | `1.0` | `0.0` | `0.6367` | `302` |
| `q_learning` | `45` | `11.00` | `1.00` | `12.0` | `1.0` | `0.0` | `0.6243` | `254` |
| `q_learning` | `46` | `11.00` | `1.00` | `12.0` | `1.0` | `0.0` | `0.6454` | `246` |
| `reinforce` | `42` | `9.10` | `1.00` | `10.0` | `0.0` | `0.0` | `29.6873` | `214` |
| `reinforce` | `43` | `9.10` | `1.00` | `10.0` | `0.0` | `0.0` | `26.5396` | `184` |
| `reinforce` | `44` | `9.10` | `1.00` | `10.0` | `0.0` | `0.0` | `28.2065` | `205` |
| `reinforce` | `45` | `9.10` | `1.00` | `10.0` | `0.0` | `0.0` | `43.2733` | `241` |
| `reinforce` | `46` | **`11.00`** | `1.00` | `12.0` | **`1.0`** | `0.0` | `37.3780` | `245` |

![Six-Panel Algorithm Comparison](../results/figures/algorithm_comparison.png)
*Figure 2: Comparative performance across all six canonical evaluation metrics (`algorithm_comparison.png`). Bars show means across training seeds; error bars indicate $\pm 1$ sample std; dots show individual runs.*

### 5.2 Value Iteration Convergence, Optimal Value Landscape, and Policy Structure

Value Iteration converges exactly (`final_residual = 0.000e+00`) in **19 synchronous sweeps** with a median wall-clock runtime of **5.45 milliseconds** (`0.00545 s`), yielding $V^*(s_0) = 9.924037$.

![Value Iteration Convergence Curve](../results/figures/value_iteration_convergence.png)
*Figure 3: Bellman residual $\max_s |V_k(s) - V_{k-1}(s)|$ across iterations (`value_iteration_convergence.png`), reaching exact zero at iteration 19.*

![Optimal State-Value Heatmap Across Masks](../results/figures/value_function_heatmap.png)
*Figure 4: Optimal state-value function $V^*(s)$ across all four collectible bitmasks (`00`, `01`, `10`, `11`).*

![Optimal Policy Arrows Across All Four Masks](../results/figures/policy_value_iteration.png)
*Figure 5: Value Iteration optimal policy $\pi^*(s)$ across all four collectible masks (`policy_value_iteration.png`).*

### 5.3 Model-Free Learning Dynamics (Tabular Q-Learning vs. REINFORCE)

Figures 6–9 compare the trial-and-error learning trajectories of Tabular Q-Learning and REINFORCE:

- **Optimality & Consistency:** **Tabular Q-Learning** matches the exact DP global optimum (`11.00 ± 0.00`, 12 steps, `C0` collected, zero collisions) on **5/5 seeds** in `0.64 s/seed` (~`52×` faster than PyTorch REINFORCE).
- **Policy-Gradient Speed vs. Local Optima:** **REINFORCE** achieves **100% goal-reaching success and zero collisions on 5/5 seeds** and crosses 90% rolling training success *earlier* than Q-Learning (`217.8 ± 25.5` eps vs. `266.8 ± 21.6` eps). However, **4/5 seeds (`42–45`)** converge to the 10-step direct route (`+9.10`, 0 collectibles) while **seed `46`** finds the 12-step `C0 -> G` optimum (`+11.00`), yielding `9.48 ± 0.85`.

![Q-Learning Training Reward Curve](../results/figures/q_learning_training_reward.png)
*Figure 6: Tabular Q-Learning 50-episode moving-average training reward across seeds `42–46`.*

![REINFORCE Training Reward Curve](../results/figures/reinforce_training_reward.png)
*Figure 7: REINFORCE 50-episode moving-average training reward across seeds `42–46`.*

![Training Success Rate Comparison](../results/figures/success_rate_vs_episodes.png)
*Figure 8: 100-episode rolling goal-reaching rate during training (`success_rate_vs_episodes.png`).*

![Side-by-Side Greedy Policy Comparison](../results/figures/policy_comparison.png)
*Figure 9: Greedy policies for `mask = 00` (`policy_comparison.png`): Value Iteration (left) and Q-Learning seed 42 (center) harvest `C0` down column 0; REINFORCE seed 42 (right) takes the 10-step central corridor.*

### 5.4 Optional Advanced Bonus Challenge (Section 6): Held-Out Robustness Under Unseen Environments

To satisfy **Section 6 (Optional Advanced Bonus Challenge — up to 5 points)**, we strictly follow the five-step held-out robustness protocol in `scripts/run_bonus_robustness.py` (configurations logged in `results/bonus_config.json`):

1. **Original-Only Training:** All three methods are trained exclusively on the canonical 6×6 Gridworld across **5 training seeds** (`42, 43, 44, 45, 46`; deterministic DP produces identical $\pi^*$ across all 5 seed slots).
2. **Three Isolated Single-Factor Held-Out Variants (`src/env/variants.py`):**

    - **Variant 1 — Starting-State Distribution Shift (`variant_start_dist`):** uniformly samples starting position from all valid non-terminal walkable cells instead of `(0, 0)` (dynamics & rewards unchanged).
    - **Variant 2 — Transition Dynamics Shift (`variant_transition_slip`):** adds 20% stochastic action slip (`slip_prob = 0.20`; start `(0, 0)` & rewards unchanged).
    - **Variant 3 — Reward Schedule Shift (`variant_reward_shift`):** reduces `collectible_reward` from `+2.0` to `0.0` (start `(0, 0)` & deterministic dynamics unchanged).
3. **Strict Freezing Verification:** All checkpoints are loaded from disk and evaluated **without retraining, fine-tuning, or re-planning** over **`100` held-out episodes per training seed per condition** (`500` episodes per method per condition on disjoint seeds `20000..20099`, `6,000` episodes total; `max_steps = 60`; `terminated == True`). Automated assertions verify bit-exact immutability of `V`, `Q`, `policy`, and every PyTorch parameter tensor before and after evaluation.

**Table 3: Official Section 6 Held-Out Bonus Robustness Results (`results/bonus_robustness_summary.csv`, Strictly Frozen Policies, 5 Seeds × 100 Episodes = 500 Episodes/Method/Condition)**

| Condition (Changed Factor) | Frozen Method | Mean Return ± Std *(Inter-Seed)* | 95% CI *(Seed / Pooled 500-ep)* | $\Delta$ Return vs. Baseline | Success Rate ± Std | $\Delta$ Success (pp) | Return Rank |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original Baseline**<br>*(None — reference)* | **Value Iteration** | **`+11.00 ± 0.00`** | `±0.00` / `±0.00` | `0.00` (`0.0%`) | **`100.0% ± 0.0%`** | `0.0 pp` | **#1** *(tie)* |
| | **Q-Learning** | **`+11.00 ± 0.00`** | `±0.00` / `±0.00` | `0.00` (`0.0%`) | **`100.0% ± 0.0%`** | `0.0 pp` | **#1** *(tie)* |
| | **REINFORCE** | `+9.48 ± 0.85` | `±1.06` / `±0.07` | `0.00` (`0.0%`) | **`100.0% ± 0.0%`** | `0.0 pp` | #3 |
| **V1: Start Shift**<br>*(Random walkable start)* | **Value Iteration** | **`+11.10 ± 0.00`** | `±0.00` / `±0.03` | **`+0.10`** (`+0.9%`) | **`100.0% ± 0.0%`** | **`0.0 pp`** | **#1** |
| | **Q-Learning** | `+3.38 ± 3.41` | `±4.23` / `±0.94` | `-7.62` (`-69.2%`) | `61.0% ± 3.7%` | `-39.0 pp` | #2 |
| | **REINFORCE** | `-6.15 ± 5.45` | `±6.77` / `±1.70` | `-15.63` (`-164.9%`) | `59.8% ± 14.2%` | `-40.2 pp` | #3 |
| **V2: Slippery 20%**<br>*(20% random action slip)* | **Value Iteration** | **`+10.22 ± 0.00`** | `±0.00` / `±0.05` | **`-0.78`** (`-7.1%`) | **`100.0% ± 0.0%`** | **`0.0 pp`** | **#1** |
| | **Q-Learning** | `+10.17 ± 0.00` | `±0.00` / `±0.05` | `-0.83` (`-7.5%`) | **`100.0% ± 0.0%`** | **`0.0 pp`** | #2 |
| | **REINFORCE** | `+6.59 ± 0.29` | `±0.36` / `±0.59` | `-2.89` (`-30.5%`) | `96.8% ± 2.2%` | `-3.2 pp` | #3 |
| **V3: Reward Shift**<br>*(`collectible_reward: 2→0`)* | **Value Iteration** | `+9.00 ± 0.00` | `±0.00` / `±0.00` | `-2.00` (`-18.2%`) | **`100.0% ± 0.0%`** | `0.0 pp` | #2 *(tie)* |
| | **Q-Learning** | `+9.00 ± 0.00` | `±0.00` / `±0.00` | `-2.00` (`-18.2%`) | **`100.0% ± 0.0%`** | `0.0 pp` | #2 *(tie)* |
| | **REINFORCE** | **`+9.08 ± 0.04`** | `±0.06` / `±0.004` | **`-0.40`** (`-4.2%`) | **`100.0% ± 0.0%`** | `0.0 pp` | **#1 (FLIP!)** |

![Bonus Robustness Comparison Across 3 Unseen Variants](../results/figures/bonus_robustness_comparison.png)
*Figure 10: Goal-reaching success rate (left) and mean episode return (right) for strictly frozen policies across the Original Baseline and the 3 single-factor unseen variants (`bonus_robustness_comparison.png`).*

![Bonus Performance Deltas Relative to Baseline](../results/figures/bonus_robustness_deltas.png)
*Figure 11: Exact performance change ($\Delta = \text{Variant} - \text{Original Baseline}$) in return (left) and success rate in percentage points (right) (`bonus_robustness_deltas.png`).*

#### Which Method Is Most Robust, and Does Method Ranking Change?
- **Most Robust Overall — Value Iteration (Frozen):** Across all three unseen perturbations, Frozen Value Iteration maintains **100.0% success rate in every single condition** (`Δ Success = 0.0 pp`), with the highest return on both **Variant 1 (`+11.10`, Δ `+0.10`)** and **Variant 2 (`+10.22`, Δ `-0.78`)**. Because DP synchronously computes optimal backups over all 144 states, it inherently knows recovery routes from arbitrary unseen start positions and slipped cells without re-planning.
- **Does the Method Ranking Change? YES — Twice!**

    1. **Tie-Breaking on V1 & V2:** On the canonical baseline, Value Iteration and Q-Learning are tied at **#1 (`+11.00`)**. Under **V1 (`Start Shift`)**, Q-Learning collapses by `-39.0 pp` success (`+3.38`, Rank #2) while VI rises to `+11.10` (Rank #1). Under **V2 (`Slip 20%`)**, VI slightly edges out Q-Learning (`+10.22` vs. `+10.17`, Rank #1 vs. #2) due to cleaner recovery actions in rarely visited cells.
    2. **Complete Ranking Inversion on V3 (`Reward Shift: C=0`):** When `collectible_reward` drops from `+2.0` to `0.0`, **REINFORCE jumps from Rank #3 to Rank #1 (`+9.08 ± 0.04`, Δ `-0.40`)**, surpassing both **Frozen Value Iteration (`+9.00`, Rank #2, Δ `-2.00`)** and **Frozen Q-Learning (`+9.00`, Rank #2, Δ `-2.00`)**! Policies that over-specialized to collecting `C0` pay two extra `-0.1` step costs for zero reward, whereas the 4/5 REINFORCE seeds that learned the direct 10-step corridor (`+9.10`) are completely insulated from the collectible reward reduction.

#### Concrete Failure Cases (Logged in `results/bonus_failure_cases.json`)
1. **Failure Case `FC-1` — Unvisited-Pocket 2-Cell Oscillation (`variant_start_dist`, Frozen Q-Learning Seed 42, Eval Seed `20001`):** Spawned at `(3, 5)` on the eastern flank, Q-Learning moves `UP` to `(0, 5)` and collects `C1` (`+2.0`, flipping mask `00 -> 10`), walks back down to `(3, 5, mask=10)`, and then **oscillates indefinitely between `(3, 5)` and `(2, 5)`** (`0` collisions, `60` steps, `truncated = True`, total return **`-3.90`**). Because canonical training always started at `(0, 0)`, Q-values in `mask = 10` along column 5 remained under-updated.
2. **Failure Case `FC-2` — Slip-Induced Obstacle Collision Trap (`variant_transition_slip`, Frozen REINFORCE Seed 42, Eval Seed `20027`):** Starting at `(0, 0)` along its narrow central path `(0,0) -> (0,2) -> (1,2)`, stochastic slips push REINFORCE off-corridor into an adjacent wall pocket where its frozen neural logits repeatedly select actions directly into obstacles, accumulating **`45` collisions** (`-0.5` each) until step-60 truncation (total return **`-24.00`**).
3. **Failure Case `FC-3` — Severe Off-Distribution Start Collapse (`variant_start_dist`, Frozen REINFORCE Seed 42, Eval Seed `20001`):** Spawned at `(3, 5)` directly above obstacle `(4, 5)`, REINFORCE deterministically selects `DOWN` into `(4, 5)` **60 consecutive times** (`60` collisions, `truncated = True`, return **`-30.00`**) because its one-hot row/col weights had never encountered `(3, 5)` during `(0, 0)`-only training.
4. **Failure Case `FC-4` — Suboptimal Frozen Detour Under Reward Shift (`variant_reward_shift`, Frozen VI & Q-Learning, Eval Seed `20000`):** Both frozen policies still traverse the 12-step southern detour `(0,0) -> (5,0) -> (5,5)` to visit `C0` even though `C0` now awards `0.0`, ending with **`+9.00`** instead of the new optimal **`+9.10`** direct path achieved by 4/5 REINFORCE seeds.

---

## 6. Discussion, Challenges, Limitations, Conclusions, and References

### 6.1 How Reward Design and Discounting ($\gamma = 0.99$) Shaped Optimal Behavior

Comparing exact discounted returns from `S = (0, 0, 00)` along the three candidate routes explains every algorithm's behavior:

- **Route A (`S -> C0 -> G`, 12 steps):** collects `C0` at step 5 ($+2.0 \cdot 0.99^4$) and `G` at step 12 ($+10.0 \cdot 0.99^{11}$) with 10 normal steps, giving **$V^*(s_0) = 9.9240$** (undiscounted `+11.00`).
- **Route B (`S -> C0 -> C1 -> G`, 24 steps):** collects `C0` at step 5, detours 12 steps to `C1` at step 17, and reaches `G` at step 24, giving discounted return **$9.5122 < 9.9240$** despite higher undiscounted return (`+11.90`), because discounting $+10.0$ by $0.99^{23}$ vs. $0.99^{11}$ loses $1.07$ in present value while adding 11 extra `-0.1` step costs.
- **Route C (`S -> G` direct, 10 steps):** reaches `G` at step 10 with 9 normal steps, giving discounted return **$8.3812$** (undiscounted `+9.10`) — a strong local attractor that captures 4 of 5 on-policy REINFORCE runs, yet unexpectedly provides immunity when `collectible_reward` drops to `0.0` in Variant 3!

### 6.2 Key Engineering Challenge: Per-Episode Mean-Centering Failure in REINFORCE

During initial experimentation, applying textbook per-episode return standardization $\hat{G}_t = (G_t - \mu_G) / (\sigma_G + \epsilon)$ produced a subtle failure mode: REINFORCE achieved **100% goal-reaching success during stochastic training** yet collapsed to **0%–50% success under deterministic `argmax` evaluation** (5/10 seeds trapped in 2-cell oscillations). In a converged 12-step winning episode, *every* step return $G_t$ is strictly positive (ranging from $\approx +9.9$ at $t=0$ to $+10.0$ at $t=11$). Subtracting the within-episode mean $\mu_G \approx 9.96$ forces early optimal moves $t \in \{0,\dots,5\}$ to receive **negative normalized returns** ($\hat{G}_t < 0$), pushing down their logits until adjacent cells form a deterministic greedy cycle. Switching to **scale-only normalization** ($\tilde{G}_t = G_t / (\sigma_G + \epsilon)$, preserving return signs) raised deterministic greedy evaluation success from **5/10 to 10/10 across tuning and benchmark seeds** without altering any hyperparameter.

### 6.3 Limitations and Future Improvements

1. **Fixed-Start Training Bias (Exposed by Variant 1):** Both model-free agents suffered ~40 percentage-point drops under `variant_start_dist` (`61.0%` and `59.8%` success). Training with **exploring starts** (`random_start=True`) would ensure broad state-space coverage across all 104 reachable states.
2. **High Variance & Premature Entropy Collapse in Vanilla REINFORCE:** Extending REINFORCE to **Actor-Critic (A2C/PPO)** with a learned state-dependent baseline $V_\phi(s)$ and explicit entropy regularization $\beta \mathcal{H}(\pi_\theta(\cdot \mid s))$ would reduce variance, avoid premature collapse to `+9.10`, and improve off-corridor slip resilience (Variant 2).
3. **Static Reward/Model Lock-In:** Frozen optimal policies cannot anticipate post-deployment reward changes (Variant 3). Successor-feature representations or online fine-tuning / Dyna-Q would enable rapid adaptation when reward weights shift at test time.

### 6.4 Conclusions

- **Value Iteration** is the strongest method when `P[s][a]` is available: exact global optimum (`+11.00`) in `5.45 ms` (`19` iterations) and **most robust overall** across unseen start-state and slip perturbations (**100% success** on all 4 bonus conditions).
- **Tabular Q-Learning** is the strongest model-free method on the canonical discrete MDP (`+11.00 ± 0.00` across `5/5` seeds in `0.64 s`) and sustains **100% success under 20% action slip** (`+10.17`), though vulnerable to unseen starting pockets (`61.0%`).
- **REINFORCE** successfully learns valid neural policies (`100%` baseline success across `5/5` seeds in `218` episodes to 90% success) once return mean-centering bias is resolved, and **ranks #1 under the unseen Reward Shift (`+9.08` vs. `+9.00`)** because its shorter direct path avoids reliance on the devalued collectible bonus.

### 6.5 References

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. (Ch. 4: Dynamic Programming; Ch. 6: Temporal-Difference Learning; Ch. 13: Policy Gradient Methods).
2. Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.
3. Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
4. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256.
5. Towers, M., et al. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. *arXiv:2407.17032* (`terminated` vs. `truncated` semantics).
6. Alamein International University, Faculty of Computer Science & Engineering (2026). *AIE322 Advanced Machine Learning Course Materials & Laboratory Notebooks*.

---

## 7. Team Contribution Table

This project was designed, implemented, verified, analyzed, and documented by our two-student team, with every Git commit, test module, and artifact tracked in `docs/CONTRIBUTION_LOG.md`. Both members independently understand all components for defense questioning.

| Team Member | Student ID | Assigned Responsibilities & Scope | Concrete Deliverables & Evidence | Verification Status |
| :--- | :---: | :--- | :--- | :---: |
| **Mohammed Ayman** | `23101455` | **Environment & MDP Design (Issue #1), Dynamic Programming (Issue #2), Bonus Robustness Challenge (Issue #8), Native Pygame Studio & Final Submission (Issue #7):** Designed canonical 6×6 Gridworld, 144-state bitmask MDP, `P[s][a]` transition kernel, `docs/mdp_spec.md`, synchronous `ValueIterationAgent`, 3 single-factor unseen bonus variants + frozen 6,000-ep evaluation runner + failure-case extractor, 3-tab Pygame RL Studio, final report PDF, and presentation slide deck. | `src/env/gridworld.py`, `src/env/variants.py`, `docs/mdp_spec.md`, `src/agents/value_iteration.py`, `src/gui/app.py`, `src/gui/theme.py`, `scripts/run_bonus_robustness.py`, `scripts/run_gui.py`, `scripts/build_pdfs.py`, `tests/test_env.py`, `tests/test_value_iteration.py`, `tests/test_bonus_variants.py`, `tests/test_integration.py`, `report/AIE322_Report.md/.pdf`, `docs/presentation_slides.pdf`, `docs/CONTRIBUTION_LOG.md`, `README.md` | Verified (`31` env + `7` VI + `2` bonus + `5` integration/GUI tests pass; `6,000`-ep frozen bonus verified) |
| **Jana Hegazy** | `23101377` | **Model-Free Tabular Q-Learning (Issue #4), PyTorch REINFORCE (Issue #5), Multi-Seed Evaluation, Seeding & Visualization Pipeline (Issue #6):** Implemented model-free TD(0) `QLearningAgent` with `_NoPEnv` guard & random tie-breaking, PyTorch `PolicyNetwork` (`14→64→64→4`) & `REINFORCEAgent` with scale-only return normalization and gradient clipping, global seeding & disjoint-seed enforcement, unified greedy evaluator, metrics aggregation, 300-DPI Matplotlib figure suite, and canonical 5-seed experiment runner. | `src/agents/q_learning.py`, `src/agents/reinforce.py`, `src/utils/seeding.py`, `src/eval/evaluate.py`, `src/eval/metrics.py`, `src/viz/plots.py`, `scripts/run_experiments.py`, `tests/test_q_learning.py`, `tests/test_reinforce.py`, `results/checkpoints/*.{npz,pt}`, `results/comparison_summary.csv`, `results/eval_per_seed.csv`, `results/training_curves.json`, `results/figures/*.png` | Verified (`11` Q-Learning + `15` REINFORCE tests pass; `verify_outputs()` & all 10 figures verified; total suite **`71/71 passed`**) |
