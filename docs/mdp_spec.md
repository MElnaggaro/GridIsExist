# Formal MDP Specification — 6×6 Gridworld Environment

This document defines the Markov Decision Process (MDP) specification for the custom 6×6 Gridworld environment implemented in [`src/env/gridworld.py`](../src/env/gridworld.py). It serves as the shared ground-truth specification for all three reinforcement learning algorithms in the AIE322 project: **Dynamic Programming (Value Iteration)**, **Tabular Q-Learning**, and **REINFORCE**.

---

## 1. Grid Layout and Connectivity

The environment is a deterministic **6×6 zero-indexed grid** with coordinates `(row, col)` where `row ∈ {0, 1, 2, 3, 4, 5}` (top to bottom) and `col ∈ {0, 1, 2, 3, 4, 5}` (left to right).

### Canonical Map

```text
     col 0  col 1  col 2  col 3  col 4  col 5
row 0:  S     .      .      X      .     C1
row 1:  .     X      .      X      .      .
row 2:  .     X      .      .      .      .
row 3:  .     .      X      X      .      .
row 4:  .     .      .      X      .      X
row 5:  C0    X      .      .      .      G
```

Canonical flat representation:
`S . . X . C1 . X . X . . . X . . . . . . X X . . . . . X . X C0 X . . . G`

| Cell Type | Symbol | Coordinates | Notes |
| :--- | :---: | :--- | :--- |
| **Start** | `S` | `(0, 0)` | Initial agent position at `reset()` |
| **Goal** | `G` | `(5, 5)` | Terminal goal position (`terminated=True`) |
| **Collectible 0** | `C0` | `(5, 0)` | Single-use collectible mapped to bit `0` (`0b01`) |
| **Collectible 1** | `C1` | `(0, 5)` | Single-use collectible mapped to bit `1` (`0b10`) |
| **Obstacles (9)** | `X` | `(0,3), (1,1), (1,3), (2,1), (3,2), (3,3), (4,3), (4,5), (5,1)` | Fixed impassable cells |
| **Walkable (27)** | `.` / `S` / `C0` / `C1` / `G` | Remaining 27 cells | All reachable from `(0, 0)` |

### Connectivity & Reachability Verification

Breadth-First Search (BFS) from `(0, 0)` over the 4-connected walkable grid confirms:
- All **27 non-obstacle cells** form a single connected component (`is_connected() == True`).
- Both collectibles (`C0`, `C1`) and the goal (`G`) are reachable (`is_goal_reachable() == True`).
- Shortest path to `G` without collectibles takes **10 steps** (return `+9.1`).
- Shortest path collecting both `C0` and `C1` before reaching `G` (`S -> C0 -> C1 -> G`) takes **24 steps** (return `+11.9`), well within the default `max_steps = 60` horizon.

---

## 2. Formal MDP Definition

The environment is modeled as a finite-horizon deterministic MDP $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma, H)$:

### 2.1 State Space $\mathcal{S}$

Each state is represented by the 3-tuple:

$$s = (\text{row}, \text{col}, \text{collected\_mask})$$

where:
- $\text{row} \in \{0, \dots, 5\}$
- $\text{col} \in \{0, \dots, 5\}$
- $\text{collected\_mask} \in \{0, 1, 2, 3\}$ is a 2-bit bitmask:

| `collected_mask` (Decimal) | Binary | Meaning |
| :---: | :---: | :--- |
| `0` | `00` | Neither `C0` nor `C1` collected |
| `1` | `01` | Only `C0` collected |
| `2` | `10` | Only `C1` collected |
| `3` | `11` | Both `C0` and `C1` collected |

#### Bijective State Encoding & Decoding

Every state maps uniquely to an integer `state_id` in $\{0, 1, \dots, 143\}$ ($6 \times 6 \times 4 = 144$ states):

```python
state_id = (row * 6 + col) * 4 + collected_mask
```

Inverse decoding (`decode_state(state_id)`):

```python
collected_mask = state_id % 4
cell_index     = state_id // 4
row            = cell_index // 6
col            = cell_index % 6
```

#### Reachable vs. Unreachable State IDs

Out of `144` total state IDs:
- **36 states** correspond to the 9 obstacle coordinates ($\times 4$ masks) and cannot be entered.
- **4 states** are impossible pre-pickup states on collectible tiles: `(5, 0, 00)`, `(5, 0, 10)` (stepping on `C0` always sets bit 0) and `(0, 5, 00)`, `(0, 5, 01)` (stepping on `C1` always sets bit 1).
- **104 states** are reachable from initial state `0 = (0, 0, 0)`.

#### Why `collected_mask` Preserves the Markov Property

If the state only stored `(row, col)`, the reward and future transitions upon entering `(5, 0)` or `(0, 5)` would depend on the agent's past trajectory (whether it already visited that cell earlier in the episode), violating the Markov property:

$$P(S_{t+1}, R_{t+1} \mid S_t, A_t, S_{t-1}, A_{t-1}, \dots) \neq P(S_{t+1}, R_{t+1} \mid S_t, A_t)$$

By embedding the 2-bit `collected_mask` directly inside the state $s = (\text{row}, \text{col}, \text{collected\_mask})$, the immediate reward and next state become strictly functions of $(s, a)$ alone, restoring the Markov property for Value Iteration, Q-Learning, and REINFORCE.

---

### 2.2 Action Space $\mathcal{A}$

Four discrete deterministic movement actions:

| Action ID | Name | Coordinate Delta $(\Delta r, \Delta c)$ | Effect |
| :---: | :--- | :---: | :--- |
| `0` | `LEFT` | `(0, -1)` | Move one column left |
| `1` | `DOWN` | `(+1, 0)` | Move one row down |
| `2` | `RIGHT` | `(0, +1)` | Move one column right |
| `3` | `UP` | `(-1, 0)` | Move one row up |

---

### 2.3 Transition Dynamics $P(s' \mid s, a)$

Transitions are **deterministic** (`probability = 1.0`). Given current state $s = (r, c, m)$ and action $a$ with delta $(\Delta r, \Delta c)$, let $(r', c') = (r + \Delta r, c + \Delta c)$:

1. **Goal Absorbing Rule:** If $(r, c) = (5, 5)$, the state is terminal; every action self-loops to $s$ with reward `0.0` and `is_terminal = True`.
2. **Obstacle Entries in `P`:** For unreachable obstacle states $(r, c) \in \text{OBSTACLES}$, `P[s][a]` stores a zero-reward self-loop `[(1.0, s, 0.0, False)]` so Value Iteration maintains $V(s_{\text{obs}}) = 0.0$.
3. **Collision (Boundary or Obstacle):** If $r' \notin \{0..5\}$, $c' \notin \{0..5\}$, or $(r', c') \in \text{OBSTACLES}$, the agent remains at $(r, c, m)$ with `collision_reward` (`-0.5`) and `is_terminal = False`.
4. **Goal Transition:** If $(r', c') = (5, 5)$, the agent moves to $(5, 5, m)$ with `goal_reward` (`+10.0`) and `is_terminal = True`.
5. **First-Time Collectible Pickup:** If $(r', c') = C_i$ and bit $i$ of $m$ is `0`, the agent moves to $(r', c', m \mid 2^i)$ with `collectible_reward` (`+2.0`) and `is_terminal = False`.
6. **Normal Movement (including Re-Visiting Collected Tiles):** Otherwise, the agent moves to $(r', c', m)$ with `step_reward` (`-0.1`) and `is_terminal = False`.

Every state-action entry in `P[state][action]` has the exact Gymnasium/Lab-4 structure:

```python
P[state][action] = [(probability, next_state, reward, is_terminal)]
```

with $\sum_{(p, \dots) \in P[s][a]} p = 1.0$ for all $144 \times 4 = 576$ state-action pairs.

---

### 2.4 Reward Function $R(s, a, s')$

Default configurable values (`RewardConfig`):

| Event | Parameter | Default Value | Condition |
| :--- | :--- | :---: | :--- |
| Reaching Goal | `goal_reward` | `+10.0` | Entering `(5, 5)` |
| First-Time Collectible | `collectible_reward` | `+2.0` | Entering `C0` or `C1` when its bit in `collected_mask` is `0` |
| Normal Movement | `step_reward` | `-0.1` | Valid move to `.`, `S`, or an already-collected `C0`/`C1` |
| Collision | `collision_reward` | `-0.5` | Attempting to move out of bounds or into `X` |

#### Locked Step-Reward Overlap Convention

Step outcome rewards are **mutually exclusive** (the event reward replaces `-0.1` rather than adding `-0.1` on top of `+10.0` or `+2.0`):
- Entering `(5, 5)` yields **`+10.0`** flat.
- First-time entry onto `C0` or `C1` yields **`+2.0`** flat; subsequent entries onto the same collectible tile yield **`-0.1`**.
- Collisions yield **`-0.5`** flat.

This single convention is implemented inside `GridworldEnv._compute_transition()` and shared identically by both `step()` and `build_transition_model()`.

---

### 2.5 Termination vs. Truncation (`max_steps = 60`)

The environment follows the Gymnasium 5-tuple `step()` contract `(next_state, reward, terminated, truncated, info)`:

- **`terminated = True`:** Set exclusively when the agent transitions into the goal `(5, 5)`.
- **`truncated = True`:** Set when `step_count >= max_steps` (`60` by default) **and** the agent did not reach the goal on that step (`not terminated`).
- **Boundary precedence:** Reaching `(5, 5)` on exactly step `max_steps` sets `terminated = True, truncated = False` (counted as a successful goal completion, not a timeout).
- **Algorithm bootstrapping rule:**
  - `terminated = True`: future value is `0` (terminal target $r$).
  - `truncated = True`: episode ends due to horizon limit, **not** goal completion; TD methods bootstrap $r + \gamma \max_{a'} Q(s', a')$ and evaluators must **not** count truncated episodes as goal-reaching successes.

---

## 3. Diagrams and Environment Logic

### 3.1 Collectible-Mask State-Transition Diagram

```mermaid
stateDiagram-v2
    [*] --> Mask00 : reset() -> (0,0,00)

    Mask00 --> Mask00 : Normal move (-0.1) / Collision (-0.5)
    Mask00 --> Mask01 : First visit C0 at (5,0) (+2.0)
    Mask00 --> Mask10 : First visit C1 at (0,5) (+2.0)
    Mask00 --> Goal : Reach (5,5) (+10.0, terminated=True)

    Mask01 --> Mask01 : Normal move or revisit C0 (-0.1) / Collision (-0.5)
    Mask01 --> Mask11 : First visit C1 at (0,5) (+2.0)
    Mask01 --> Goal : Reach (5,5) (+10.0, terminated=True)

    Mask10 --> Mask10 : Normal move or revisit C1 (-0.1) / Collision (-0.5)
    Mask10 --> Mask11 : First visit C0 at (5,0) (+2.0)
    Mask10 --> Goal : Reach (5,5) (+10.0, terminated=True)

    Mask11 --> Mask11 : Normal move or revisit C0/C1 (-0.1) / Collision (-0.5)
    Mask11 --> Goal : Reach (5,5) (+10.0, terminated=True)

    Goal --> [*]
```

### 3.2 `step(action)` Logic Flowchart

```mermaid
flowchart TD
    A["step(action)"] --> B{"Already terminated or truncated?"}
    B -- Yes --> C["Return (state, 0.0, terminated, truncated, info)"]
    B -- No --> D["Increment step_count"]
    D --> E["Compute candidate (nr, nc) = (row + dr, col + dc)"]
    E --> F{"Out of bounds OR (nr, nc) in OBSTACLES?"}
    F -- Yes --> G["Stay at (row, col, mask); reward = collision_reward (-0.5)"]
    F -- No --> H["Update position to (nr, nc)"]
    H --> I{"(nr, nc) == GOAL (5, 5)?"}
    I -- Yes --> J["reward = goal_reward (+10.0); terminated = True"]
    I -- No --> K{"(nr, nc) is uncollected C0 or C1?"}
    K -- Yes --> L["Set collectible bit in mask; reward = collectible_reward (+2.0)"]
    K -- No --> M["reward = step_reward (-0.1)"]
    G --> N{"not terminated AND step_count >= max_steps?"}
    L --> N
    M --> N
    J --> O["Return (next_state, reward, terminated, truncated, info)"]
    N -- Yes --> P["truncated = True"] --> O
    N -- No --> O
```

### 3.3 Environment Pseudocode

```text
function RESET(seed):
    if seed is not None: initialize RNG(seed)
    row, col       <- (0, 0)
    collected_mask <- 0
    step_count     <- 0
    terminated     <- False
    truncated      <- False
    return ENCODE_STATE(row, col, collected_mask), info

function STEP(action):
    validate action in {0, 1, 2, 3}
    if terminated or truncated:
        return GET_STATE(), 0.0, terminated, truncated, info

    step_count <- step_count + 1
    next_id, reward, terminated, collision, collected_new <- COMPUTE_TRANSITION(GET_STATE(), action)
    row, col, collected_mask <- DECODE_STATE(next_id)

    if not terminated and step_count >= max_steps:
        truncated <- True

    return next_id, reward, terminated, truncated, info

function BUILD_TRANSITION_MODEL():
    P <- empty dict
    for s in 0 .. 143:
        P[s] <- empty dict
        for a in 0 .. 3:
            next_s, reward, is_term, _, _ <- COMPUTE_TRANSITION(s, a)
            P[s][a] <- [(1.0, next_s, reward, is_term)]
    verify sum(prob for prob, *_ in P[s][a]) == 1.0 for all (s, a)
    return P
```

---

## 4. Python Interface Summary (`GridworldEnv`)

| Method / Attribute | Signature / Type | Description |
| :--- | :--- | :--- |
| `GridworldEnv(...)` | `max_steps=60`, `goal_reward=10.0`, `collectible_reward=2.0`, `step_reward=-0.1`, `collision_reward=-0.5`, `reward_config=None` | Initializes environment and builds `self.P` |
| `reset(seed=None)` | `(state_id: int, info: dict)` | Resets to `(0, 0, 0)` |
| `step(action)` | `(next_state: int, reward: float, terminated: bool, truncated: bool, info: dict)` | Executes one action |
| `get_state()` | `int` | Returns current encoded state ID (`0..143`) |
| `is_terminal(state=None)` | `bool` | Checks whether `state` (or current state) is `(5, 5, *)` |
| `render(mode="ansi")` | `str` | Renders ASCII grid and status (`"ansi"` or `"human"`) |
| `encode_state(row, col, collected_mask)` | `int` | Encodes state tuple (also accepts a single 3-tuple) |
| `decode_state(state_id)` | `(int, int, int)` | Decodes `0..143` into `(row, col, collected_mask)` |
| `build_transition_model()` | `dict[int, dict[int, list[tuple]]]` | Builds, verifies, and stores `self.P` |
| `is_connected()` / `is_goal_reachable()` | `bool` | BFS checks verifying map connectivity and reachability |
