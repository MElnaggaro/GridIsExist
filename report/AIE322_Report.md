# GridIsExist: Design, Implementation, and Comparative Analysis of Dynamic Programming, Tabular Q-Learning, and Policy-Gradient Reinforcement Learning on a Custom 6×6 Gridworld

**Alamein International University — Faculty of Computer Science & Engineering**  
**Course:** AIE322 — Advanced Machine Learning  
**Project Repository:** `GridIsExist`  
**Date:** December 2026  

| Team Member | Student Name *(Fill Before Submission)* | Student ID | Primary Role |
| :--- | :--- | :--- | :--- |
| **Member 1** | `[Member 1 Full Name]` | `[ID-1]` | Environment & Formal MDP Design (`src/env/gridworld.py`, `docs/mdp_spec.md`) |
| **Member 2** | `[Member 2 Full Name]` | `[ID-2]` | Dynamic Programming Solver (`src/agents/value_iteration.py`, `tests/test_value_iteration.py`) |
| **Member 3** | `[Member 3 Full Name]` | `[ID-3]` | Tabular Q-Learning Agent (`src/agents/q_learning.py`, `tests/test_q_learning.py`) |
| **Member 4** | `[Member 4 Full Name]` | `[ID-4]` | PyTorch REINFORCE Policy Gradient (`src/agents/reinforce.py`, `tests/test_reinforce.py`) |
| **Member 5** | `[Member 5 Full Name]` | `[ID-5]` | Unified Evaluation, Bonus Robustness, Pygame Studio & Report Integration (`src/eval/`, `src/viz/`, `src/gui/`) |

---

## 1. Introduction, Project Objectives, and Game Description

### 1.1 Motivation and Project Objectives

Reinforcement Learning (RL) studies sequential decision-making under uncertainty, where an autonomous agent interacts with an environment to maximize expected cumulative discounted reward. Across the RL literature, solution methods divide into three foundational paradigms:

1. **Model-Based Dynamic Programming (DP):** computes exact optimal value functions and policies when the Markov Decision Process (MDP) transition kernel $P(s', r \mid s, a)$ is explicitly known.
2. **Model-Free Value-Based Temporal-Difference (TD) Learning:** estimates action-value functions $Q(s, a)$ directly from sampled transitions $(s_t, a_t, r_t, s_{t+1})$ via bootstrapping without accessing $P$.
3. **Model-Free Policy-Based Learning (Policy Gradient):** parameterizes a stochastic policy $\pi_\theta(a \mid s)$ with a differentiable function approximator (neural network) and optimizes $\theta$ directly via gradient ascent on expected episodic return.

The primary objective of **GridIsExist** is to design a non-trivial, self-contained 2D Gridworld game in Python from scratch, formulate it rigorously as a finite-horizon Markov Decision Process, implement one representative algorithm from each of the three paradigms **entirely from scratch** (**Value Iteration**, **Tabular Q-Learning**, and **Monte Carlo REINFORCE**), and evaluate them fairly under an identical environment, reward structure, and held-out multi-seed protocol. Additionally, as an optional **Bonus Robustness Study**, we evaluate how frozen policies trained on the canonical game generalize to unfamiliar runtime changes (stochastic slip perturbations, randomized start positions, and structural corridor blockages) compared against model-based re-planning, and provide an interactive **Pygame RL Studio** (`src/gui/`) unifying human play, agent inspection, live training, and figure visualization.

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
*Figure 1: The interactive Pygame RL Studio (`python -m src.gui`), displaying live Q-Learning policy arrows, value heatmap overlay, breadcrumb trajectory, state action-value bars, and batch evaluation telemetry.*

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

The codebase is organized into decoupled packages verified by **68 automated `pytest` tests**:

- `src/env/`: `gridworld.py` (canonical 144-state MDP, `RewardConfig`, transition verifier, ASCII renderer) and `variants.py` (`VariantGridworldEnv` supporting slip noise, random starts, and custom obstacles with exact stochastic `P` reconstruction).
- `src/agents/`: `value_iteration.py`, `q_learning.py`, and `reinforce.py`, each exposing a consistent `select_action`, `save`, `load`, and standalone CLI entry point (`python -m src.agents.<name>`).
- `src/utils/seeding.py`: `set_global_seed(seed)` seeding `PYTHONHASHSEED`, Python `random`, NumPy, and PyTorch deterministic kernels, plus `assert_disjoint_seeds()` enforcing zero train/eval seed overlap.
- `src/eval/`: `evaluate.py` (unified greedy policy wrapper `make_policy_fn` and rollout evaluator `evaluate_policy`) and `metrics.py` (rolling averages, episodes-to-90%-success, CSV readers/writers, multi-seed aggregation).
- `src/viz/plots.py`: automated 300-DPI Matplotlib figure generator building all 9 figures strictly from saved disk artifacts in `results/`.
- `src/gui/`: native **Pygame RL Studio** (`app.py`, `theme.py`) providing interactive human/AI play, live wall editing, frame-sliced training with real-time curves, and an embedded results/figures browser.
- `scripts/`: `run_experiments.py` (full multi-seed benchmark + automated `verify_outputs()` integrity assertions), `run_bonus_robustness.py` (unfamiliar variant benchmark), and `run_gui.py`.

### 4.2 Hyperparameter Configuration and Evaluation Protocol

All experiments share the exact canonical configuration recorded in `results/config.json`:

| Component | Parameter | Value | Notes |
| :--- | :--- | :--- | :--- |
| **Shared MDP** | Grid / Horizon / $\gamma$ | `6×6` (144 states), `max_steps = 60`, $\gamma = 0.99$ | Identical across all 3 algorithms |
| **Shared Rewards** | Goal / Collectible / Step / Collision | `+10.0` / `+2.0` / `-0.1` / `-0.5` | Mutually exclusive step outcome rule |
| **Seeding Split** | Training vs. Held-Out Eval Seeds | Train: `[42, 43, 44, 45, 46]` · Eval: `10000..10099` | Disjoint (`100` eval episodes per model) |
| **Value Iteration** | Threshold $\theta$ / Timing Repeats | $\theta = 10^{-6}$, `max_iter = 10000`, `20` timed runs | 1 warm-up run discarded; median runtime reported |
| **Q-Learning** | Episodes / $\alpha$ / $\varepsilon$ Schedule | `3000` eps, $\alpha = 0.10$, $\varepsilon: 1.0 \to 0.05$ ($\times 0.998$/ep) | Greedy `argmax` during held-out evaluation |
| **REINFORCE** | Episodes / Optimizer / MLP / Clip | `3000` eps, Adam $\text{lr}=10^{-3}$, `[64, 64]`, `clip = 1.0` | Scale-only return normalization; `argmax` eval |

**Note on Deterministic Evaluation Variance:** Because the canonical Gridworld has a fixed map and deterministic transitions, any deterministic greedy policy produces the exact same trajectory across all 100 evaluation episodes (`n_unique_trajectories = 1`, within-run `std_reward = 0.0`). Following proper experimental methodology, we never treat repeated deterministic rollouts as independent samples; instead, **all reported $\pm$ standard deviations in `comparison_summary.csv` measure sample standard deviation (`ddof = 1`) across the 5 independent training seeds**.

---

## 5. Evaluation Results and Comparative Analysis

### 5.1 Quantitative Comparison on the Canonical 6×6 Gridworld

Table 1 reports the aggregated metrics from `results/comparison_summary.csv`, and Table 2 lists every individual run from `results/eval_per_seed.csv`.

**Table 1: Aggregated Performance Summary Across Independent Training Seeds (`results/comparison_summary.csv`)**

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
*Figure 2: Comparative performance across all six evaluation metrics (`results/figures/algorithm_comparison.png`). Bars indicate the mean across independent training seeds; error bars show $\pm 1$ sample std; black dots show individual runs.*

### 5.2 Value Iteration Convergence, Optimal Value Landscape, and Policy Structure

Value Iteration converges exactly (`final_residual = 0.000e+00`) in **19 synchronous sweeps** with a median wall-clock runtime of **5.45 milliseconds** (`0.00545 s`), yielding $V^*(s_0) = 9.924037$. Because the longest optimal trajectory in this acyclic finite MDP has finite length, synchronous backups propagate exact terminal and collectible rewards across all 104 reachable states in fewer than 20 iterations.

![Value Iteration Convergence Curve](../results/figures/value_iteration_convergence.png)
*Figure 3: Bellman residual $\max_s |V_k(s) - V_{k-1}(s)|$ on a logarithmic axis across iterations (`value_iteration_convergence.png`), crossing $\theta = 10^{-6}$ and reaching exact zero at iteration 19.*

![Optimal State-Value Heatmap Across Masks](../results/figures/value_function_heatmap.png)
*Figure 4: Optimal state-value function $V^*(s)$ across all four collectible bitmasks (`00`, `01`, `10`, `11`). Notice how cell `(4, 0)` adjacent to `C0` drops from $V^* = 10.12$ in mask `00` (when `C0` still awards `+2.0`) to $V^* = 8.12$ in mask `01` (once `C0` is spent).*

![Optimal Policy Arrows Across All Four Masks](../results/figures/policy_value_iteration.png)
*Figure 5: Value Iteration optimal policy $\pi^*(s)$ across all four collectible masks (`policy_value_iteration.png`). In mask `00`, arrows from `(0, 0)` point south down column 0 to harvest `C0` at `(5, 0)` before heading east to `G`; in mask `01`, arrows from `(4, 0)` turn east immediately rather than stepping onto the already collected `(5, 0)` tile.*

### 5.3 Model-Free Learning Dynamics (Tabular Q-Learning vs. REINFORCE)

Figures 6–9 illustrate how the two model-free methods learn through trial-and-error interaction:

- **Optimality & Consistency:** **Tabular Q-Learning** matches the exact DP global optimum (`11.00 ± 0.00`, 12 steps, `C0` collected, zero collisions) on **all 5 out of 5 seeds** in just `0.64 s` per seed (~`117×` slower than DP, ~`52×` faster than PyTorch REINFORCE). Persistent $\varepsilon$-greedy exploration ($\varepsilon_{\min} = 0.05$, reaching $0.05$ around episode $1,496$) ensures every corridor and collectible transition is continually sampled and backed up via off-policy $\max_{a'} Q(s', a')$.
- **Policy-Gradient Speed vs. Local Optima:** **REINFORCE** achieves **100% goal-reaching success and zero collisions on all 5 seeds** and actually crosses the 90% rolling training-success threshold *earlier* than Q-Learning (`217.8 ± 25.5` episodes vs. `266.8 ± 21.6` episodes) because Q-Learning continues random exploratory actions while $\varepsilon$ is still high ($\varepsilon \approx 0.58$ at episode 270). However, **4 of 5 REINFORCE seeds (`42–45`) converge to the 10-step direct goal path (`reward = 9.10`, 0 collectibles)**, while **seed `46` discovers the globally optimal 12-step `C0 -> G` route (`reward = 11.00`)**, yielding an aggregate mean reward of `9.48 ± 0.85`. Once an on-policy Categorical network assigns near-unity probability to turning east at `(3, 0)` toward the central corridor, the entropy of $\pi_\theta$ collapses and the southern detour through `(4, 0) -> (5, 0)` is no longer sampled.

![Q-Learning Training Reward Curve](../results/figures/q_learning_training_reward.png)
*Figure 6: Tabular Q-Learning 50-episode moving-average training reward across seeds `42–46` (`q_learning_training_reward.png`). Note that training reward remains slightly below `+11.0` due to ongoing $\varepsilon_{\min} = 0.05$ exploratory steps, while greedy evaluation achieves `+11.00`.*

![REINFORCE Training Reward Curve](../results/figures/reinforce_training_reward.png)
*Figure 7: REINFORCE 50-episode moving-average training reward across seeds `42–46` (`reinforce_training_reward.png`), showing rapid ascent within the first 400 episodes and visible inter-seed variance between `+9.1` and `+11.0` attractors.*

![Training Success Rate Comparison](../results/figures/success_rate_vs_episodes.png)
*Figure 8: 100-episode rolling goal-reaching rate during training (`success_rate_vs_episodes.png`). Both algorithms reach and sustain near-100% goal completion well before episode 600.*

![Side-by-Side Greedy Policy Comparison](../results/figures/policy_comparison.png)
*Figure 9: Greedy policies for `mask = 00` (`policy_comparison.png`): Value Iteration (left) and Q-Learning seed 42 (center) route south along column 0 to collect `C0`, whereas REINFORCE seed 42 (right) turns east at row 3 to take the 10-step direct route to `G`.*

### 5.4 Bonus Study: Robustness Under Unfamiliar Environment Modifications

To test generalization beyond the fixed deterministic training map, `scripts/run_bonus_robustness.py` evaluates all frozen checkpoints (without re-training) alongside **Re-planned Value Iteration** (which solves the modified variant's `P`) across 100 held-out episodes (`10000..10099`) on four unfamiliar perturbations (`results/bonus_robustness_summary.csv`):

**Table 3: Bonus Robustness Results Across Unfamiliar Game Variants (`results/bonus_robustness_summary.csv`)**

| Environment Variant | VI (Re-planned on Variant $P$) | VI (Frozen Canonical) | Q-Learning (Frozen, 5 Seeds) | REINFORCE (Frozen, 5 Seeds) |
| :--- | :---: | :---: | :---: | :---: |
| **Canonical Map** *(ref)* | **`100.0%`** (`+11.00`) | **`100.0%`** (`+11.00`) | **`100.0% ± 0.0%`** (`+11.00 ± 0.00`) | **`100.0% ± 0.0%`** (`+9.48 ± 0.85`) |
| **Slippery 10%** (`p=0.10`) | **`100.0%`** (`+10.60`) | **`100.0%`** (`+10.62`) | **`100.0% ± 0.0%`** (`+10.60 ± 0.00`) | `98.0% ± 1.4%` (`+7.78 ± 0.40`) |
| **Slippery 20%** (`p=0.20`) | **`100.0%`** (`+10.21`) | **`100.0%`** (`+10.23`) | **`100.0% ± 0.0%`** (`+10.21 ± 0.00`) | `97.4% ± 3.6%` (`+7.27 ± 0.53`) |
| **Random Walkable Start** | **`100.0%`** (`+11.14`) | **`100.0%`** (`+11.14`) | `61.2% ± 1.6%` (`+3.32 ± 4.00`) | `58.8% ± 16.3%` (`-6.49 ± 6.25`) |
| **Blocked Corridor `(4, 2)`** | **`100.0%`** (**`+11.70`**, 2 collectibles) | `0.0%` (`-25.10`) | `0.0% ± 0.0%` (`-25.10 ± 0.00`) | **`40.0% ± 54.8%`** (`-12.58 ± 19.83`) |

![Bonus Robustness Evaluation Across Unfamiliar Variants](../results/figures/bonus_robustness.png)
*Figure 10: Goal-reaching success rate (left) and mean episode reward (right) across five environment variants (`bonus_robustness.png`).*

Three striking insights emerge from Table 3 and Figure 10:

1. **Resilience to Stochastic Slip (`slip_10`, `slip_20`):** Frozen VI and Frozen Q-Learning maintain **100.0% success** even under 20% random action slips (`reward = 10.21`), because Q-Learning's $\varepsilon$-greedy exploration thoroughly learned recovery actions in cells neighboring the main corridor. REINFORCE remains strong (`98.0%` and `97.4%` success) but experiences occasional collisions (`3.6` per episode at 20% slip) when pushed into off-corridor states where the neural network saw few training samples.
2. **Full-Table Planning vs. Start-State Specialization (`random_start`):** Frozen VI achieves **100.0% success (`+11.14` reward)** from arbitrary starting cells *without re-planning*, because DP computes $\pi^*(s)$ across all 144 states simultaneously. Conversely, Q-Learning (`61.2%`) and REINFORCE (`58.8%`) degrade sharply when spawned in upper-right pockets (near `C1`) that were rarely visited once `(0, 0)` rollouts converged onto lower/central corridors.
3. **Structural Adaptation vs. Route Diversity (`blocked_corridor` at `(4, 2)`):** Placing a new wall at `(4, 2)` severs the southern route `(5, 0) -> (5, 5)`. Both Frozen VI and all 5 Q-Learning seeds drop to **0.0% success (`-25.10` reward)**, collecting `C0` and then colliding into `(4, 2)` until truncation. Surprisingly, **Frozen REINFORCE achieves `40.0% ± 54.8%` success** (2 of the 4 central-corridor seeds route through `(2, 2) -> (2, 4) -> (5, 5)` above the `(3,2)-(4,3)` obstacle cluster, completely bypassing `(4, 2)`!). Meanwhile, **Re-planned Value Iteration achieves 100.0% success (`+11.70` reward in 26 steps)**, automatically rerouting up through the upper-right corridor to collect **both `C0` and `C1`** on its way to `G`.

---

## 6. Discussion, Challenges, Limitations, Conclusions, and References

### 6.1 How Reward Design and Discounting ($\gamma = 0.99$) Shaped Optimal Behavior

A key design lesson is the interaction between step penalties (`-0.1`), collectible bonuses (`+2.0`), goal reward (`+10.0`), and discounting ($\gamma = 0.99$). Comparing the exact discounted returns from `S = (0, 0, 00)` along the three candidate routes explains every algorithm's behavior:

- **Route A (`S -> C0 -> G`, 12 steps):** collects `C0` at step 5 ($+2.0 \cdot 0.99^4$) and `G` at step 12 ($+10.0 \cdot 0.99^{11}$) with 10 normal steps, giving **$V^*(s_0) = 9.9240$** (undiscounted `+11.00`).
- **Route B (`S -> C0 -> C1 -> G`, 24 steps):** collects `C0` at step 5, detours 12 steps to `C1` at step 17, and reaches `G` at step 24, giving discounted return **$9.5122 < 9.9240$** despite higher undiscounted return (`+11.90`), because discounting $+10.0$ by $0.99^{23}$ vs. $0.99^{11}$ loses $1.07$ in present value while adding 11 extra `-0.1` step costs.
- **Route C (`S -> G` direct, 10 steps):** reaches `G` at step 10 with 9 normal steps, giving discounted return **$8.3812$** (undiscounted `+9.10`) — a strong local attractor that captures 4 of 5 on-policy REINFORCE runs.

### 6.2 Key Engineering Challenge: Per-Episode Mean-Centering Failure in REINFORCE

During initial experimentation, applying textbook per-episode return standardization $\hat{G}_t = (G_t - \mu_G) / (\sigma_G + \epsilon)$ produced a subtle failure mode: REINFORCE achieved **100% goal-reaching success during stochastic training** yet collapsed to **0%–50% success under deterministic `argmax` evaluation** (5/10 seeds trapped in 2-cell oscillations). In a converged 12-step winning episode, *every* step return $G_t$ is strictly positive (ranging from $\approx +9.9$ at $t=0$ to $+10.0$ at $t=11$). Subtracting the within-episode mean $\mu_G \approx 9.96$ forces the early optimal moves $t \in \{0,\dots,5\}$ to have **negative normalized returns** ($\hat{G}_t < 0$), actively pushing down their logits until two adjacent cells form a deterministic greedy cycle while stochastic sampling still occasionally escapes. Switching to **scale-only normalization** ($\tilde{G}_t = G_t / (\sigma_G + \epsilon)$, preserving return signs) raised deterministic greedy evaluation success from **5/10 to 10/10 across tuning and benchmark seeds** without altering any hyperparameter.

### 6.3 Limitations and Future Improvements

1. **Tabular Scaling & Fixed Start Exposure:** Tabular representations ($144 \times 4$) do not generalize across spatial neighbors and leave unvisited regions untrained when episodes always start at `(0, 0)`. Training with exploring starts (`random_start=True`) or potential-based reward shaping would directly close the `random_start` gap observed in Section 5.4.
2. **High Variance & Premature Entropy Collapse in Vanilla REINFORCE:** Monte Carlo returns without a learned state-dependent baseline $V_\phi(s)$ exhibit higher gradient variance and can lock into the `+9.10` direct corridor early. Extending REINFORCE to **Actor-Critic (A2C/PPO)** with an explicit entropy bonus $\beta \mathcal{H}(\pi_\theta(\cdot \mid s))$ would encourage sustained exploration of `C0` while keeping advantage centering unbiased across episodes.
3. **Static Model Assumption in DP:** Value Iteration is orders of magnitude faster (`5.45 ms`) and globally optimal, but requires exact knowledge of `P[s][a]`; model-based RL methods such as **Dyna-Q** could combine online transition learning with rapid background planning to adapt to `blocked_corridor` changes automatically without prior access to `P`.

### 6.4 Conclusions

- **When the transition model $P$ is known**, **Value Iteration** is unmatched: it converges in `19` iterations (`5.45 ms`) to the exact global optimum (`+11.00`, `100%` success), generalizes across all start states (`100%` on `random_start`), and adapts instantaneously via re-planning when obstacles change (`+11.70` on `blocked_corridor`).
- **When $P$ is unknown**, **Tabular Q-Learning** is the top model-free performer on discrete state spaces, matching DP's exact `+11.00` optimal policy across **5/5 seeds** in `0.64 s` per seed and maintaining **100% success under 20% stochastic action slip**.
- **REINFORCE** validates neural policy-gradient learning from scratch (`100%` goal success across **5/5 seeds** using compact 14-dim features), reaches 90% training success fastest in episode count (`217.8` eps), and exhibits diverse corridor solutions, at the cost of higher compute (`33.0 s`/seed) and susceptibility to local route optima (`9.48 ± 0.85`).

### 6.5 References

1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press. (Ch. 4: Dynamic Programming; Ch. 6: Temporal-Difference Learning; Ch. 13: Policy Gradient Methods).
2. Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.
3. Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.
4. Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256.
5. Towers, M., et al. (2024). Gymnasium: A Standard Interface for Reinforcement Learning Environments. *arXiv:2407.17032* (`terminated` vs. `truncated` time-limit semantics).
6. Alamein International University, Faculty of Computer Science & Engineering (2026). *AIE322 Advanced Machine Learning Course Materials & RL Laboratory Notebooks*.

---

## 7. Team Contribution Table

All five team members contributed across design, implementation, testing, analysis, and final presentation preparation. Detailed evidence and file-level artifacts are tracked in `docs/CONTRIBUTION_LOG.md`.

| Team Member | Assigned Modules & Responsibilities | Concrete Deliverables & Evidence | Verification Status |
| :--- | :--- | :--- | :---: |
| **Member 1**<br>`[Name / ID]` | **Environment & Formal MDP Design:** Designed the 6×6 canonical map, 2-bit collectible mask state encoding (`144` states), mutually exclusive reward kernel, transition builder `P[s][a]`, and BFS connectivity checks. | `src/env/gridworld.py`, `docs/mdp_spec.md`, `tests/test_env.py` (`31` unit tests), Report §§1–2 | Verified (`31/31` tests pass) |
| **Member 2**<br>`[Name / ID]` | **Model-Based Dynamic Programming:** Implemented synchronous Value Iteration from scratch in NumPy, terminal non-bootstrapping, 20-repeat runtime benchmarking, policy extraction, and `.npz`/JSON serialization. | `src/agents/value_iteration.py`, `tests/test_value_iteration.py` (`7` unit tests), `results/value_iteration.json`, Report §3.1 | Verified (`19` iters, `7/7` tests pass) |
| **Member 3**<br>`[Name / ID]` | **Model-Free Tabular Q-Learning:** Implemented model-free TD(0) Q-Learning with `_NoPEnv` model-access guard, uniform random tie-breaking, terminal vs. truncated targets, configurable $\varepsilon$-decay, and `.npy`/`.npz` persistence. | `src/agents/q_learning.py`, `tests/test_q_learning.py` (`11` unit tests), `results/checkpoints/q_learning_seed42..46.npz`, Report §3.2 | Verified (`11.00` on 5/5 seeds, `11/11` tests pass) |
| **Member 4**<br>`[Name / ID]` | **Policy-Gradient REINFORCE (PyTorch):** Built 14-dim `encode_state`, `PolicyNetwork` (`14-64-64-4`), discounted MC returns, scale-only return normalization fix, gradient clipping (`1.0`), and `.pt` checkpointing. | `src/agents/reinforce.py`, `tests/test_reinforce.py` (`15` unit tests), `results/checkpoints/reinforce_seed42..46.pt`, Report §§3.3 & 6.2 | Verified (`100%` success on 5/5 seeds, `15/15` tests pass) |
| **Member 5**<br>`[Name / ID]` | **Unified Evaluation, Bonus Variants, Pygame Studio & Final Integration:** Built global seeding, held-out evaluator, 300-DPI plot suite, unfamiliar variants benchmark, interactive Pygame GUI Studio, report PDF, and presentation deck. | `src/utils/seeding.py`, `src/eval/`, `src/viz/plots.py`, `src/env/variants.py`, `src/gui/`, `scripts/`, `tests/test_integration.py`, `report/AIE322_Report.pdf`, `docs/presentation_slides.pdf` | Verified (`68/68` total tests & `verify_outputs()` pass) |
