"""Full-featured modern Pygame GUI Studio for the AIE322 Gridworld RL Project.

Provides three integrated workspaces in one native Pygame window:
1. Arena & Play      - Human play or live agent rollout (VI / Q-Learning / REINFORCE),
                       unfamiliar environment variants, live obstacle editor, policy
                       arrows, V/Q/probability heatmaps, and state Q/pi inspector.
2. Live Training Lab - Frame-sliced non-blocking training from scratch with adjustable
                       hyperparameters, real-time reward & success curves, checkpoint
                       saving, and one-click deployment to the Arena.
3. Benchmark & Plots - Interactive viewer for ``comparison_summary.csv``,
                       ``bonus_robustness_summary.csv``, and all 300-DPI figures.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pygame
import torch

from src.agents.q_learning import QLearningAgent
from src.agents.reinforce import REINFORCEAgent, encode_state
from src.agents.value_iteration import ValueIterationAgent
from src.env.gridworld import (
    ACTION_DELTAS,
    ACTION_NAMES,
    COLLECTIBLES,
    DOWN,
    GOAL_POS,
    GRID_COLS,
    GRID_ROWS,
    LEFT,
    NUM_ACTIONS,
    OBSTACLES,
    RIGHT,
    START_POS,
    UP,
    GridworldEnv,
)
from src.env.variants import VARIANTS, VariantGridworldEnv
from src.eval.evaluate import evaluate_policy, make_policy_fn
from src.eval.metrics import read_csv_rows, rolling_mean
from src.gui.renderer3d import Gridworld3DRenderer
from src.gui.theme import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_PRIMARY,
    ACCENT_ROSE,
    ACCENT_TEAL,
    ALGO_COLORS,
    BG_CANVAS,
    BG_CARD,
    BG_CARD_ALT,
    BG_HEADER,
    BORDER_ACTIVE,
    BORDER_SUBTLE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TILE_BASE,
    TILE_CUSTOM_OBS,
    TILE_GOAL,
    TILE_GRID_LINE,
    TILE_OBSTACLE,
    TILE_START,
    UIButton,
    clear_font_cache,
    draw_card,
    draw_line_chart,
    draw_pill,
    draw_text,
    draw_vector_arrow,
    heatmap_color,
    lerp_color,
)
from src.utils.seeding import set_global_seed

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"

SPEED_OPTIONS: Tuple[int, ...] = (1, 2, 4, 8, 15)
EPISODE_CHOICES: Tuple[int, ...] = (300, 500, 1000, 2000, 3000, 5000)
ALPHA_CHOICES: Tuple[float, ...] = (0.05, 0.10, 0.20, 0.30)
LR_CHOICES: Tuple[float, ...] = (5e-4, 1e-3, 2e-3, 5e-3)
GAMMA_CHOICES: Tuple[float, ...] = (0.90, 0.95, 0.99, 0.999)
DECAY_CHOICES: Tuple[float, ...] = (0.990, 0.995, 0.998, 0.999)
THETA_CHOICES: Tuple[float, ...] = (1e-4, 1e-6, 1e-8)

ALGO_TITLES: Dict[str, str] = {
    "human": "Human Play",
    "value_iteration": "Value Iteration",
    "q_learning": "Tabular Q-Learning",
    "reinforce": "REINFORCE",
}

FIGURE_CATALOG: Tuple[Tuple[str, str], ...] = (
    ("algorithm_comparison.png", "Algorithm Comparison (6 Metrics)"),
    ("q_learning_training_reward.png", "Q-Learning Reward Curve"),
    ("reinforce_training_reward.png", "REINFORCE Reward Curve"),
    ("success_rate_vs_episodes.png", "Training Success Rate"),
    ("value_iteration_convergence.png", "Value Iteration Convergence"),
    ("value_function_heatmap.png", "Optimal Value Heatmap V*(s)"),
    ("policy_value_iteration.png", "VI Optimal Policy (4 Masks)"),
    ("policy_comparison.png", "Greedy Policy Comparison"),
    ("bonus_robustness_comparison.png", "Bonus: Frozen Robustness"),
    ("bonus_robustness_deltas.png", "Bonus: Baseline Deltas (Δ)"),
)


class GridworldStudioApp:
    """Main Pygame Studio window and state machine."""

    def __init__(
        self,
        width: int = 1360,
        height: int = 840,
        results_dir: Path = RESULTS_DIR,
        headless: bool = False,
    ) -> None:
        self.results_dir = Path(results_dir).resolve()
        self.headless = headless
        clear_font_cache()
        pygame.init()
        pygame.font.init()

        flags = 0 if headless else pygame.RESIZABLE
        self.screen = pygame.display.set_mode((width, height), flags)
        pygame.display.set_caption("GridIsExist — AIE322 Reinforcement Learning Studio")
        self.clock = pygame.time.Clock()
        self.running = True

        # Navigation & toast feedback
        self.active_tab: str = "arena"  # "arena" | "train" | "results"
        self.toast_msg: str = "Ready — Choose an agent or play with Arrow keys / WASD"
        self.toast_color = ACCENT_CYAN
        self.buttons: List[UIButton] = []
        self.grid_cell_rects: Dict[Tuple[int, int], pygame.Rect] = {}

        # Precomputed (144, 14) feature batch for fast single-pass REINFORCE rendering
        self._all_state_features: torch.Tensor = torch.stack([encode_state(s) for s in range(144)])
        self._rf_frame_probs: Optional[List[List[float]]] = None

        # Loaded checkpoints & live-trained models
        self.available_seeds: List[int] = [42, 43, 44, 45, 46]
        self.vi_frozen: Optional[ValueIterationAgent] = None
        self.vi_active: Optional[ValueIterationAgent] = None
        self.q_checkpoints: Dict[str, QLearningAgent] = {}
        self.rf_checkpoints: Dict[str, REINFORCEAgent] = {}
        self._load_checkpoints()

        # Arena state
        self.controller: str = "value_iteration"  # human | value_iteration | q_learning | reinforce
        self.vi_replan: bool = False  # Strictly frozen by default (matches §6 Bonus protocol)
        self.q_choice_idx: int = 0
        self.rf_choice_idx: int = 0
        self.variant_key: str = "original_baseline"
        self.edit_obstacles: bool = False
        self.custom_obstacles: Set[Tuple[int, int]] = set()

        self.show_arrows: bool = True
        self.show_heatmap: bool = True
        self.show_trail: bool = True
        self.view_mode: str = "3d"  # "3d" perspective models | "2d" top-down
        self.renderer_3d: Gridworld3DRenderer = Gridworld3DRenderer()
        self.viewport_3d: pygame.Rect = pygame.Rect(0, 0, 1, 1)
        self._orbit_dragging: bool = False
        self._drag_last_pos: Tuple[int, int] = (0, 0)
        self.playing: bool = False
        self.speed_idx: int = 1  # 2x default
        self.episode_seed: int = 42
        self._step_accum: float = 0.0

        # Active Arena environment & episode telemetry
        self.env: GridworldEnv = GridworldEnv()
        self.state: int = 0
        self.total_reward: float = 0.0
        self.last_reward: float = 0.0
        self.last_action: Optional[int] = None
        self.steps: int = 0
        self.collisions: int = 0
        self.collectibles_count: int = 0
        self.terminated: bool = False
        self.truncated: bool = False
        self.last_slipped: bool = False
        self.last_collision: bool = False
        self.collision_flash: float = 0.0
        self.trail: List[Tuple[int, int]] = []
        self.anim_pos: List[float] = [0.0, 0.0]
        self.batch_eval_summary: Optional[Dict[str, float]] = None

        self._rebuild_arena_env(reset_episode=True)

        # Tab 2: Live Training Lab state
        self.train_algo: str = "q_learning"  # value_iteration | q_learning | reinforce
        self.train_variant: str = "canonical"
        self.ep_idx: int = 3       # 2000 episodes default for snappy live training
        self.alpha_idx: int = 1    # 0.10
        self.lr_idx: int = 1       # 1e-3
        self.gamma_idx: int = 2    # 0.99
        self.decay_idx: int = 2    # 0.998
        self.theta_idx: int = 1    # 1e-6
        self.train_seed: int = 42

        self.is_training: bool = False
        self.train_env: Optional[GridworldEnv] = None
        self.live_agent: Any = None
        self.train_ep_cursor: int = 0
        self.train_target_eps: int = 0
        self.train_start_clock: float = 0.0
        self.train_elapsed: float = 0.0
        self.live_rewards: List[float] = []
        self.live_success: List[float] = []
        self.live_deltas: List[float] = []
        self.live_eval_result: Optional[Dict[str, float]] = None

        # Tab 3: Benchmark & Figures Gallery state
        self.results_subview: str = "figures"  # canonical | bonus | figures
        self.selected_fig_idx: int = 0
        self._fig_cache: Dict[Tuple[str, Tuple[int, int]], pygame.Surface] = {}
        self.canonical_rows: List[Dict[str, Any]] = []
        self.bonus_rows: List[Dict[str, Any]] = []
        self._reload_result_tables()

    # ------------------------------------------------------------------ loading
    def _set_toast(self, msg: str, color=ACCENT_CYAN) -> None:
        self.toast_msg = msg
        self.toast_color = color

    def _load_checkpoints(self) -> None:
        ckpt_dir = self.results_dir / "checkpoints"
        vi_path = ckpt_dir / "value_iteration.npz"
        if not vi_path.exists():
            vi_path = self.results_dir / "value_iteration_model.npz"
        if vi_path.exists():
            self.vi_frozen = ValueIterationAgent().load(vi_path)
        else:
            vi = ValueIterationAgent(env=GridworldEnv())
            vi.solve()
            self.vi_frozen = vi

        self.q_checkpoints.clear()
        self.rf_checkpoints.clear()
        for seed in self.available_seeds:
            qp = ckpt_dir / f"q_learning_seed{seed}.npz"
            if qp.exists():
                qa = QLearningAgent()
                qa.load(qp)
                self.q_checkpoints[f"Seed {seed}"] = qa
            rp = ckpt_dir / f"reinforce_seed{seed}.pt"
            if rp.exists():
                ra = REINFORCEAgent()
                ra.load(rp)
                ra.policy.eval()
                self.rf_checkpoints[f"Seed {seed}"] = ra

    def _reload_result_tables(self) -> None:
        comp_path = self.results_dir / "comparison_summary.csv"
        bonus_path = self.results_dir / "bonus_robustness_summary.csv"
        self.canonical_rows = read_csv_rows(comp_path) if comp_path.exists() else []
        self.bonus_rows = read_csv_rows(bonus_path) if bonus_path.exists() else []
        self._fig_cache.clear()

    # ------------------------------------------------------------------ arena env & agents
    def _make_variant_instance(
        self, variant_key: str, extra_obs: Sequence[Tuple[int, int]] = ()
    ) -> GridworldEnv:
        base_kwargs = dict(VARIANTS[variant_key]["kwargs"])
        merged_obs = set(tuple(c) for c in base_kwargs.get("extra_obstacles", ())) | set(extra_obs)
        if not base_kwargs and not merged_obs:
            return GridworldEnv()
        base_kwargs["extra_obstacles"] = sorted(merged_obs)
        return VariantGridworldEnv(**base_kwargs)

    def _rebuild_arena_env(self, reset_episode: bool = True) -> None:
        self.env = self._make_variant_instance(self.variant_key, sorted(self.custom_obstacles))
        if self.vi_replan:
            vi = ValueIterationAgent(env=self.env, gamma=0.99, theta=1e-6)
            vi.solve()
            self.vi_active = vi
        else:
            self.vi_active = self.vi_frozen
        self.batch_eval_summary = None
        if reset_episode:
            self.reset_arena_episode()

    def reset_arena_episode(self) -> None:
        self.state, info = self.env.reset(seed=self.episode_seed)
        self.total_reward = 0.0
        self.last_reward = 0.0
        self.last_action = None
        self.steps = 0
        self.collisions = 0
        self.collectibles_count = int(info.get("collectibles_count", 0))
        self.terminated = False
        self.truncated = False
        self.last_slipped = False
        self.last_collision = False
        self.collision_flash = 0.0
        r, c, _ = GridworldEnv.decode_state(self.state)
        self.trail = [(r, c)]
        self.anim_pos = [float(r), float(c)]
        self._step_accum = 0.0
        self.renderer_3d.reset_effects()

    def _current_q_key_and_agent(self) -> Tuple[str, Optional[QLearningAgent]]:
        if not self.q_checkpoints:
            return ("Untrained", None)
        keys = list(self.q_checkpoints.keys())
        self.q_choice_idx %= len(keys)
        k = keys[self.q_choice_idx]
        return k, self.q_checkpoints[k]

    def _current_rf_key_and_agent(self) -> Tuple[str, Optional[REINFORCEAgent]]:
        if not self.rf_checkpoints:
            return ("Untrained", None)
        keys = list(self.rf_checkpoints.keys())
        self.rf_choice_idx %= len(keys)
        k = keys[self.rf_choice_idx]
        return k, self.rf_checkpoints[k]

    def _active_agent_obj(self) -> Any:
        if self.controller == "value_iteration":
            return self.vi_active if self.vi_replan else self.vi_frozen
        if self.controller == "q_learning":
            return self._current_q_key_and_agent()[1]
        if self.controller == "reinforce":
            return self._current_rf_key_and_agent()[1]
        return None

    def _get_reinforce_all_probs(self, agent: REINFORCEAgent) -> List[List[float]]:
        """Compute action probabilities for all 144 states in one batched pass without .numpy()."""
        if self._rf_frame_probs is None:
            with torch.no_grad():
                feats = self._all_state_features.to(agent.device)
                logits = agent.policy(feats)
                self._rf_frame_probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
        return self._rf_frame_probs

    def _greedy_action_for_state(self, state_id: int) -> int:
        agent = self._active_agent_obj()
        if agent is None:
            return RIGHT
        if isinstance(agent, ValueIterationAgent):
            return agent.select_action(state_id)
        if isinstance(agent, QLearningAgent):
            return int(np.argmax(agent.Q[state_id]))
        if isinstance(agent, REINFORCEAgent):
            probs = self._get_reinforce_all_probs(agent)[state_id]
            return int(np.argmax(probs))
        return RIGHT

    def _action_scores_for_state(self, state_id: int) -> Tuple[List[float], str]:
        """Return 4 action scores and label unit ('Q*(s,a)', 'Q(s,a)', or 'pi(a|s)')."""
        agent = self._active_agent_obj()
        if isinstance(agent, ValueIterationAgent) and agent.Q.size:
            return [float(x) for x in agent.Q[state_id]], "Q*(s, a)"
        if isinstance(agent, QLearningAgent):
            return [float(x) for x in agent.Q[state_id]], "Q(s, a)"
        if isinstance(agent, REINFORCEAgent):
            probs = self._get_reinforce_all_probs(agent)[state_id]
            return [float(x) for x in probs], "pi(a | s)"
        if self.vi_active is not None and self.vi_active.Q.size:
            return [float(x) for x in self.vi_active.Q[state_id]], "Hint Q*(s, a)"
        return [0.0, 0.0, 0.0, 0.0], "N/A"

    def _cell_scalar_value(self, state_id: int) -> float:
        agent = self._active_agent_obj()
        if isinstance(agent, ValueIterationAgent) and agent.V.size:
            return float(agent.V[state_id])
        if isinstance(agent, QLearningAgent):
            return float(np.max(agent.Q[state_id]))
        if isinstance(agent, REINFORCEAgent):
            scores, _ = self._action_scores_for_state(state_id)
            return float(max(scores))
        if self.vi_active is not None and self.vi_active.V.size:
            return float(self.vi_active.V[state_id])
        return 0.0

    def step_arena(self, explicit_action: Optional[int] = None) -> None:
        if self.terminated or self.truncated:
            self.playing = False
            if explicit_action is not None:
                self._set_toast("Episode finished — press R or click Reset to start a new episode", ACCENT_AMBER)
            return
        if explicit_action is not None:
            action = explicit_action
        else:
            if self.controller == "human":
                return
            action = self._greedy_action_for_state(self.state)

        prev_state = self.state
        prev_collectibles = self.collectibles_count
        nxt, reward, terminated, truncated, info = self.env.step(action)
        self.state = int(nxt)
        self.last_action = int(action)
        self.last_reward = float(reward)
        self.total_reward += float(reward)
        self.steps += 1
        self.terminated = bool(terminated)
        self.truncated = bool(truncated)
        self.last_slipped = bool(info.get("slipped", False))
        self.last_collision = bool(info.get("collision", False))
        if self.last_collision:
            self.collisions += 1
            self.collision_flash = 1.0
        self.collectibles_count = int(info.get("collectibles_count", self.collectibles_count))
        r, c, _ = GridworldEnv.decode_state(self.state)
        if not self.trail or self.trail[-1] != (r, c):
            self.trail.append((r, c))
        self.renderer_3d.on_agent_step(
            action=int(info.get("executed_action", action)),
            new_row=r,
            new_col=c,
            moved=(self.state != prev_state),
            collision=self.last_collision,
            slipped=self.last_slipped,
            collected_now=(self.collectibles_count > prev_collectibles),
            goal_reached=self.terminated,
            reward=float(reward),
        )

        if self.terminated:
            self.playing = False
            self._set_toast(
                f"Goal reached in {self.steps} steps! Total reward: {self.total_reward:+.2f}",
                ACCENT_EMERALD,
            )
        elif self.truncated:
            self.playing = False
            self._set_toast(
                f"Episode truncated at {self.steps} steps (reward {self.total_reward:+.2f})",
                ACCENT_ROSE,
            )

    def _run_quick_arena_eval(self) -> None:
        agent = self._active_agent_obj()
        if agent is None:
            self._set_toast("Select an RL agent (VI / Q-Learning / REINFORCE) to evaluate", ACCENT_AMBER)
            return
        eval_env = self._make_variant_instance(self.variant_key, sorted(self.custom_obstacles))
        ev = evaluate_policy(make_policy_fn(agent), eval_env, range(10_000, 10_020))
        self.batch_eval_summary = ev["summary"]
        s = self.batch_eval_summary
        self._set_toast(
            f"20-ep eval: success={s['success_rate']*100:.0f}%, mean reward={s['mean_reward']:.2f}, steps={s['mean_length']:.1f}",
            ACCENT_EMERALD,
        )

    def _toggle_custom_obstacle(self, cell: Tuple[int, int]) -> None:
        protected = {START_POS, GOAL_POS} | set(COLLECTIBLES)
        if cell in protected or cell in OBSTACLES:
            self._set_toast("Cannot edit canonical fixed obstacles, Start, Goal, or Collectibles", ACCENT_AMBER)
            return
        candidate = set(self.custom_obstacles)
        if cell in candidate:
            candidate.remove(cell)
        else:
            candidate.add(cell)
        try:
            _ = self._make_variant_instance(self.variant_key, sorted(candidate))
        except ValueError as exc:
            self._set_toast(f"Blocked: {exc}", ACCENT_ROSE)
            return
        self.custom_obstacles = candidate
        self._rebuild_arena_env(reset_episode=True)
        self._set_toast(f"Updated custom obstacles ({len(self.custom_obstacles)} active)", ACCENT_CYAN)

    # ------------------------------------------------------------------ live training lab
    def start_live_training(self) -> None:
        set_global_seed(self.train_seed)
        self.train_env = self._make_variant_instance(self.train_variant)
        self.live_rewards = []
        self.live_success = []
        self.live_deltas = []
        self.live_eval_result = None
        self.train_ep_cursor = 0
        self.train_start_clock = time.perf_counter()
        self.train_elapsed = 0.0

        gamma = GAMMA_CHOICES[self.gamma_idx]
        if self.train_algo == "value_iteration":
            theta = THETA_CHOICES[self.theta_idx]
            agent = ValueIterationAgent(env=self.train_env, gamma=gamma, theta=theta)
            solved = agent.solve()
            self.train_elapsed = time.perf_counter() - self.train_start_clock
            self.live_agent = agent
            self.live_deltas = list(solved["deltas"])
            self.is_training = False
            ev_env = self._make_variant_instance(self.train_variant)
            self.live_eval_result = evaluate_policy(make_policy_fn(agent), ev_env, range(10_000, 10_100))["summary"]
            self._set_toast(
                f"Value Iteration converged in {solved['iterations']} iters ({self.train_elapsed*1000:.2f} ms)",
                ACCENT_EMERALD,
            )
            return

        self.train_target_eps = EPISODE_CHOICES[self.ep_idx]
        if self.train_algo == "q_learning":
            self.live_agent = QLearningAgent(
                alpha=ALPHA_CHOICES[self.alpha_idx],
                gamma=gamma,
                eps_start=1.0,
                eps_min=0.05,
                eps_decay=DECAY_CHOICES[self.decay_idx],
                seed=self.train_seed,
            )
        else:
            self.live_agent = REINFORCEAgent(
                lr=LR_CHOICES[self.lr_idx],
                gamma=gamma,
                seed=self.train_seed,
            )
            self.live_agent.policy.train()
        self.is_training = True
        self._set_toast(
            f"Training {self.train_algo} for {self.train_target_eps} episodes (seed={self.train_seed})...",
            ACCENT_CYAN,
        )

    def _advance_training_slice(self) -> None:
        if not self.is_training or self.live_agent is None or self.train_env is None:
            return
        batch = 35 if self.train_algo == "q_learning" else 6
        target = min(self.train_target_eps, self.train_ep_cursor + batch)

        while self.train_ep_cursor < target:
            ep_seed = self.train_seed if self.train_ep_cursor == 0 else None
            state, _ = self.train_env.reset(seed=ep_seed)
            terminated = truncated = False

            if isinstance(self.live_agent, QLearningAgent):
                total = 0.0
                while not (terminated or truncated):
                    act = self.live_agent.select_action(state, explore=True)
                    nxt, r, terminated, truncated, _ = self.train_env.step(act)
                    self.live_agent.update(state, act, r, nxt, terminated, truncated)
                    total += float(r)
                    state = nxt
                self.live_agent.decay_epsilon()
                self.live_rewards.append(total)
                self.live_success.append(float(terminated))
            elif isinstance(self.live_agent, REINFORCEAgent):
                lps, rs = [], []
                while not (terminated or truncated):
                    act, lp = self.live_agent._sample(state)
                    state, r, terminated, truncated, _ = self.train_env.step(act)
                    lps.append(lp)
                    rs.append(float(r))
                rets = self.live_agent.normalize_returns(
                    self.live_agent.compute_returns(rs, self.live_agent.gamma),
                    center=self.live_agent.center_returns,
                )
                self.live_agent.update_policy(lps, rets)
                self.live_rewards.append(float(sum(rs)))
                self.live_success.append(float(terminated))

            self.train_ep_cursor += 1

        self.train_elapsed = time.perf_counter() - self.train_start_clock
        if self.train_ep_cursor >= self.train_target_eps:
            self.is_training = False
            ev_env = self._make_variant_instance(self.train_variant)
            self.live_eval_result = evaluate_policy(
                make_policy_fn(self.live_agent), ev_env, range(10_000, 10_100)
            )["summary"]
            self._set_toast(
                f"Finished {self.train_target_eps} eps in {self.train_elapsed:.1f}s — "
                f"Eval success: {self.live_eval_result['success_rate']*100:.0f}% "
                f"(reward {self.live_eval_result['mean_reward']:.2f})",
                ACCENT_EMERALD,
            )

    def _deploy_live_agent_to_arena(self) -> None:
        if self.live_agent is None:
            self._set_toast("Train an agent first before deploying to Arena", ACCENT_AMBER)
            return
        self.variant_key = self.train_variant
        self.custom_obstacles.clear()
        if isinstance(self.live_agent, ValueIterationAgent):
            self.vi_frozen = self.live_agent
            self.vi_active = self.live_agent
            self.controller = "value_iteration"
        elif isinstance(self.live_agent, QLearningAgent):
            label = f"Live (s={self.train_seed})"
            self.q_checkpoints[label] = self.live_agent
            self.q_choice_idx = list(self.q_checkpoints.keys()).index(label)
            self.controller = "q_learning"
        elif isinstance(self.live_agent, REINFORCEAgent):
            self.live_agent.policy.eval()
            label = f"Live (s={self.train_seed})"
            self.rf_checkpoints[label] = self.live_agent
            self.rf_choice_idx = list(self.rf_checkpoints.keys()).index(label)
            self.controller = "reinforce"
        self._rebuild_arena_env(reset_episode=True)
        self.active_tab = "arena"
        self._set_toast(f"Deployed live-trained {self.train_algo} agent to Arena!", ACCENT_EMERALD)

    def _save_live_checkpoint(self) -> None:
        if self.live_agent is None:
            self._set_toast("No trained model in memory to save", ACCENT_AMBER)
            return
        ckpt_dir = self.results_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ext = ".pt" if isinstance(self.live_agent, REINFORCEAgent) else ".npz"
        out = self.live_agent.save(ckpt_dir / f"gui_{self.train_algo}_seed{self.train_seed}{ext}").resolve()
        try:
            disp = str(out.relative_to(ROOT_DIR))
        except ValueError:
            disp = out.name
        self._set_toast(f"Saved checkpoint: {disp}", ACCENT_EMERALD)

    # ------------------------------------------------------------------ UI button dispatch
    def _add_btn(
        self,
        key: str,
        rect: pygame.Rect,
        label: str,
        active: bool = False,
        accent=ACCENT_PRIMARY,
        enabled: bool = True,
        font_size: int = 13,
    ) -> UIButton:
        btn = UIButton(key, rect, label, active=active, accent=accent, enabled=enabled, font_size=font_size)
        self.buttons.append(btn)
        return btn

    def handle_action(self, key: str) -> None:
        if key.startswith("tab:"):
            self.active_tab = key.split(":", 1)[1]
            if self.active_tab == "results":
                self._reload_result_tables()
            return

        # Arena actions
        if key.startswith("ctrl:"):
            self.controller = key.split(":", 1)[1]
            self.playing = False
            self.batch_eval_summary = None
            mode_msg = (
                "Human mode — use Arrow keys or WASD to move!"
                if self.controller == "human"
                else f"Active agent: {ALGO_TITLES.get(self.controller, self.controller)}"
            )
            self._set_toast(mode_msg, ALGO_COLORS.get(self.controller, ACCENT_CYAN))
        elif key == "vi_replan_toggle":
            self.vi_replan = not self.vi_replan
            self._rebuild_arena_env(reset_episode=False)
            self._set_toast(f"VI Re-planning: {'ON (adapts to variant)' if self.vi_replan else 'OFF (frozen canonical)'}")
        elif key == "q_prev":
            self.q_choice_idx -= 1
            self.batch_eval_summary = None
        elif key == "q_next":
            self.q_choice_idx += 1
            self.batch_eval_summary = None
        elif key == "rf_prev":
            self.rf_choice_idx -= 1
            self.batch_eval_summary = None
        elif key == "rf_next":
            self.rf_choice_idx += 1
            self.batch_eval_summary = None
        elif key.startswith("var:"):
            self.variant_key = key.split(":", 1)[1]
            self.playing = False
            self._rebuild_arena_env(reset_episode=True)
            self._set_toast(f"Environment: {VARIANTS[self.variant_key]['label']} — {VARIANTS[self.variant_key]['description']}")
        elif key == "toggle_edit_obs":
            self.edit_obstacles = not self.edit_obstacles
            self._set_toast(
                "Obstacle Editor ON — click walkable tiles on the grid to add/remove walls"
                if self.edit_obstacles
                else "Obstacle Editor OFF"
            )
        elif key == "clear_custom_obs":
            self.custom_obstacles.clear()
            self._rebuild_arena_env(reset_episode=True)
            self._set_toast("Cleared custom obstacles")
        elif key == "toggle_arrows":
            self.show_arrows = not self.show_arrows
        elif key == "toggle_heatmap":
            self.show_heatmap = not self.show_heatmap
        elif key == "toggle_trail":
            self.show_trail = not self.show_trail
        elif key == "view:2d":
            self.view_mode = "2d"
            self._orbit_dragging = False
            self._set_toast("Switched to 2D Top-Down View", ACCENT_CYAN)
        elif key == "view:3d":
            self.view_mode = "3d"
            self._set_toast("Switched to 3D Perspective View — drag or Q/E to orbit, wheel to zoom", ACCENT_PRIMARY)
        elif key == "toggle_view":
            self.handle_action("view:2d" if self.view_mode == "3d" else "view:3d")
        elif key == "cam:hero":
            self.renderer_3d.camera.set_preset("hero")
        elif key == "cam:iso":
            self.renderer_3d.camera.set_preset("iso")
        elif key == "cam:low":
            self.renderer_3d.camera.set_preset("low")
        elif key == "cam:top3d":
            self.renderer_3d.camera.set_preset("top3d")
        elif key == "cam:orbit":
            self.renderer_3d.camera.auto_orbit = not self.renderer_3d.camera.auto_orbit
            self._set_toast(
                f"3D Auto-Orbit {'ON' if self.renderer_3d.camera.auto_orbit else 'OFF'}",
                ACCENT_CYAN,
            )
        elif key == "cam:rot_l":
            self.renderer_3d.camera.orbit_by(-18.0)
        elif key == "cam:rot_r":
            self.renderer_3d.camera.orbit_by(18.0)
        elif key == "cam:zoom_in":
            self.renderer_3d.camera.zoom_by(-0.8)
        elif key == "cam:zoom_out":
            self.renderer_3d.camera.zoom_by(0.8)
        elif key == "play_pause":
            if self.controller == "human":
                self._set_toast("Switch to an RL agent to auto-play, or use Arrow keys / WASD!", ACCENT_AMBER)
            else:
                if self.terminated or self.truncated:
                    self.reset_arena_episode()
                self.playing = not self.playing
        elif key == "step_once":
            self.playing = False
            if self.controller == "human":
                self._set_toast("In Human mode, press Arrow keys or WASD to step", ACCENT_AMBER)
            else:
                self.step_arena()
        elif key == "reset_ep":
            self.playing = False
            self.reset_arena_episode()
        elif key.startswith("speed:"):
            self.speed_idx = int(key.split(":", 1)[1])
        elif key == "seed_dec":
            self.episode_seed = max(0, self.episode_seed - 1)
            self.reset_arena_episode()
        elif key == "seed_inc":
            self.episode_seed += 1
            self.reset_arena_episode()
        elif key == "seed_rand":
            self.episode_seed = random.randint(1, 9999)
            self.reset_arena_episode()
        elif key == "arena_eval20":
            self._run_quick_arena_eval()

        # Training Lab actions
        elif key.startswith("talgo:"):
            if not self.is_training:
                self.train_algo = key.split(":", 1)[1]
        elif key.startswith("tvar:"):
            if not self.is_training:
                self.train_variant = key.split(":", 1)[1]
        elif key == "ep_dec" and not self.is_training:
            self.ep_idx = max(0, self.ep_idx - 1)
        elif key == "ep_inc" and not self.is_training:
            self.ep_idx = min(len(EPISODE_CHOICES) - 1, self.ep_idx + 1)
        elif key == "lr_dec" and not self.is_training:
            if self.train_algo == "q_learning":
                self.alpha_idx = max(0, self.alpha_idx - 1)
            else:
                self.lr_idx = max(0, self.lr_idx - 1)
        elif key == "lr_inc" and not self.is_training:
            if self.train_algo == "q_learning":
                self.alpha_idx = min(len(ALPHA_CHOICES) - 1, self.alpha_idx + 1)
            else:
                self.lr_idx = min(len(LR_CHOICES) - 1, self.lr_idx + 1)
        elif key == "gamma_dec" and not self.is_training:
            self.gamma_idx = max(0, self.gamma_idx - 1)
        elif key == "gamma_inc" and not self.is_training:
            self.gamma_idx = min(len(GAMMA_CHOICES) - 1, self.gamma_idx + 1)
        elif key == "aux_dec" and not self.is_training:
            if self.train_algo == "value_iteration":
                self.theta_idx = max(0, self.theta_idx - 1)
            else:
                self.decay_idx = max(0, self.decay_idx - 1)
        elif key == "aux_inc" and not self.is_training:
            if self.train_algo == "value_iteration":
                self.theta_idx = min(len(THETA_CHOICES) - 1, self.theta_idx + 1)
            else:
                self.decay_idx = min(len(DECAY_CHOICES) - 1, self.decay_idx + 1)
        elif key == "tseed_dec" and not self.is_training:
            self.train_seed = max(0, self.train_seed - 1)
        elif key == "tseed_inc" and not self.is_training:
            self.train_seed += 1
        elif key == "train_start_stop":
            if self.is_training:
                self.is_training = False
                self._set_toast(f"Stopped training at episode {self.train_ep_cursor}", ACCENT_AMBER)
            else:
                self.start_live_training()
        elif key == "train_deploy":
            self._deploy_live_agent_to_arena()
        elif key == "train_save":
            self._save_live_checkpoint()

        # Results & Figures Gallery actions
        elif key.startswith("rsub:"):
            self.results_subview = key.split(":", 1)[1]
        elif key.startswith("fig:"):
            self.selected_fig_idx = int(key.split(":", 1)[1])
        elif key == "reload_results":
            self._load_checkpoints()
            self._reload_result_tables()
            self._set_toast("Reloaded results CSVs, checkpoints, and figures from disk", ACCENT_EMERALD)

    # ------------------------------------------------------------------ event & update loop
    def process_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE and not self.headless:
                w = max(1180, event.w)
                h = max(760, event.h)
                self.screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
                self._fig_cache.clear()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                pos = event.pos
                for btn in reversed(self.buttons):
                    if btn.enabled and btn.rect.collidepoint(pos):
                        self.handle_action(btn.key)
                        break
                else:
                    if self.active_tab == "arena":
                        if self.view_mode == "3d" and self.viewport_3d.collidepoint(pos):
                            if self.edit_obstacles:
                                picked = self.renderer_3d.camera.pick_cell(pos[0], pos[1])
                                if picked is not None:
                                    self._toggle_custom_obstacle(picked)
                            else:
                                self._orbit_dragging = True
                                self._drag_last_pos = pos
                        elif self.view_mode == "2d" and self.edit_obstacles:
                            for cell, rect in self.grid_cell_rects.items():
                                if rect.collidepoint(pos):
                                    self._toggle_custom_obstacle(cell)
                                    break
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (2, 3):
                if self.active_tab == "arena" and self.view_mode == "3d" and self.viewport_3d.collidepoint(event.pos):
                    self._orbit_dragging = True
                    self._drag_last_pos = event.pos
            elif event.type == pygame.MOUSEBUTTONUP and event.button in (1, 2, 3):
                self._orbit_dragging = False
            elif event.type == pygame.MOUSEMOTION:
                if self._orbit_dragging and self.active_tab == "arena" and self.view_mode == "3d":
                    dx = event.pos[0] - self._drag_last_pos[0]
                    dy = event.pos[1] - self._drag_last_pos[1]
                    self._drag_last_pos = event.pos
                    self.renderer_3d.camera.orbit_by(-dx * 0.45, dy * 0.32)
            elif event.type == pygame.MOUSEWHEEL:
                if (
                    self.active_tab == "arena"
                    and self.view_mode == "3d"
                    and self.viewport_3d.collidepoint(pygame.mouse.get_pos())
                ):
                    self.renderer_3d.camera.zoom_by(-event.y * 0.55)
            elif event.type == pygame.KEYDOWN:
                self._handle_key(event.key)

    def _handle_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key in (pygame.K_1, pygame.K_KP1):
            self.handle_action("tab:arena")
        elif key in (pygame.K_2, pygame.K_KP2):
            self.handle_action("tab:train")
        elif key in (pygame.K_3, pygame.K_KP3):
            self.handle_action("tab:results")
        elif self.active_tab == "arena":
            if key == pygame.K_SPACE:
                self.handle_action("play_pause")
            elif key == pygame.K_n:
                self.handle_action("step_once")
            elif key == pygame.K_r:
                self.handle_action("reset_ep")
            elif key == pygame.K_v:
                self.handle_action("toggle_view")
            elif self.view_mode == "3d" and key == pygame.K_q:
                self.renderer_3d.camera.orbit_by(-16.0)
            elif self.view_mode == "3d" and key == pygame.K_e:
                self.renderer_3d.camera.orbit_by(16.0)
            elif self.view_mode == "3d" and key == pygame.K_LEFTBRACKET:
                self.renderer_3d.camera.zoom_by(0.75)
            elif self.view_mode == "3d" and key == pygame.K_RIGHTBRACKET:
                self.renderer_3d.camera.zoom_by(-0.75)
            elif self.controller == "human":
                keymap = {
                    pygame.K_LEFT: LEFT,
                    pygame.K_a: LEFT,
                    pygame.K_DOWN: DOWN,
                    pygame.K_s: DOWN,
                    pygame.K_RIGHT: RIGHT,
                    pygame.K_d: RIGHT,
                    pygame.K_UP: UP,
                    pygame.K_w: UP,
                }
                if key in keymap:
                    self.step_arena(explicit_action=keymap[key])

    def update(self, dt: float) -> None:
        # Smooth agent token animation & collision flash decay
        target_r, target_c, _ = GridworldEnv.decode_state(self.state)
        rate = min(1.0, dt * 16.0)
        self.anim_pos[0] += (float(target_r) - self.anim_pos[0]) * rate
        self.anim_pos[1] += (float(target_c) - self.anim_pos[1]) * rate
        if self.collision_flash > 0.0:
            self.collision_flash = max(0.0, self.collision_flash - dt * 2.8)
        self.renderer_3d.update(dt)

        # Auto-step Arena rollout
        if self.active_tab == "arena" and self.playing and self.controller != "human":
            steps_per_sec = float(SPEED_OPTIONS[self.speed_idx]) * 2.5
            self._step_accum += dt * steps_per_sec
            while self._step_accum >= 1.0 and self.playing:
                self._step_accum -= 1.0
                self.step_arena()

        # Frame-sliced live training
        if self.is_training:
            self._advance_training_slice()

    # ------------------------------------------------------------------ rendering
    def render(self) -> None:
        self.buttons.clear()
        self.grid_cell_rects.clear()
        self._rf_frame_probs = None
        self.screen.fill(BG_CANVAS)
        w, h = self.screen.get_size()
        mouse_pos = pygame.mouse.get_pos()

        self._draw_header(w)
        content_rect = pygame.Rect(16, 74, w - 32, h - 114)

        if self.active_tab == "arena":
            self._draw_arena_tab(content_rect)
        elif self.active_tab == "train":
            self._draw_train_tab(content_rect)
        else:
            self._draw_results_tab(content_rect)

        for btn in self.buttons:
            btn.draw(self.screen, mouse_pos)

        self._draw_footer(w, h)
        pygame.display.flip()

    def _draw_header(self, w: int) -> None:
        header_rect = pygame.Rect(0, 0, w, 62)
        pygame.draw.rect(self.screen, BG_HEADER, header_rect)
        # Sleek sunset-arcade gradient stripe along header bottom
        seg_w = max(1, w // 4)
        pygame.draw.line(self.screen, ACCENT_PRIMARY, (0, 61), (seg_w, 61), 2)
        pygame.draw.line(self.screen, ACCENT_ROSE, (seg_w, 61), (seg_w * 2, 61), 2)
        pygame.draw.line(self.screen, ACCENT_AMBER, (seg_w * 2, 61), (seg_w * 3, 61), 2)
        pygame.draw.line(self.screen, ACCENT_EMERALD, (seg_w * 3, 61), (w, 61), 2)

        # Logo emblem with subtle glowing outline
        badge = pygame.Rect(18, 13, 36, 36)
        pygame.draw.rect(self.screen, ACCENT_PRIMARY, badge, border_radius=10)
        pygame.draw.rect(self.screen, lerp_color(ACCENT_PRIMARY, ACCENT_CYAN, 0.55), badge, width=2, border_radius=10)
        draw_text(self.screen, "RL", badge.center, size=15, bold=True, color=TEXT_PRIMARY, align="center")

        draw_text(self.screen, "GridIsExist Studio", (64, 11), size=18, bold=True, color=TEXT_PRIMARY)
        draw_text(
            self.screen,
            "AIE322 Custom 6×6 Gridworld • DP / Q-Learning / REINFORCE",
            (64, 34),
            size=12,
            color=TEXT_SECONDARY,
        )

        # Top navigation tabs
        tabs = [
            ("tab:arena", "1  Arena & Play", "arena"),
            ("tab:train", "2  Live Training Lab", "train"),
            ("tab:results", "3  Benchmark & Plots", "results"),
        ]
        tab_w = 186
        start_x = w - (len(tabs) * (tab_w + 10)) - 18
        for idx, (key, label, tab_id) in enumerate(tabs):
            rect = pygame.Rect(start_x + idx * (tab_w + 10), 13, tab_w, 36)
            self._add_btn(key, rect, label, active=(self.active_tab == tab_id), accent=ACCENT_PRIMARY, font_size=13)

    def _draw_footer(self, w: int, h: int) -> None:
        bar = pygame.Rect(0, h - 32, w, 32)
        pygame.draw.rect(self.screen, BG_HEADER, bar)
        pygame.draw.line(self.screen, BORDER_SUBTLE, (0, h - 32), (w, h - 32), 1)
        pygame.draw.circle(self.screen, self.toast_color, (24, h - 16), 4)
        draw_text(self.screen, self.toast_msg, (36, h - 16), size=12, color=TEXT_SECONDARY, align="midleft")
        fps_txt = f"{self.clock.get_fps():4.0f} FPS  •  Keys: [1-3] Tabs  [V] 2D/3D  [Space] Play  [N] Step  [R] Reset"
        draw_text(self.screen, fps_txt, (w - 18, h - 16), size=11, color=TEXT_MUTED, mono=True, align="midright")

    # ------------------------------------------------------------------ Tab 1: Arena
    def _draw_arena_tab(self, area: pygame.Rect) -> None:
        left_w = 328
        right_w = 368
        gap = 14
        left_rect = pygame.Rect(area.x, area.y, left_w, area.height)
        right_rect = pygame.Rect(area.right - right_w, area.y, right_w, area.height)
        center_rect = pygame.Rect(
            left_rect.right + gap,
            area.y,
            area.width - left_w - right_w - 2 * gap,
            area.height,
        )

        self._draw_arena_controls(left_rect)
        self._draw_grid_board(center_rect)
        self._draw_arena_telemetry(right_rect)

    def _draw_arena_controls(self, panel: pygame.Rect) -> None:
        draw_card(self.screen, panel)
        x = panel.x + 14
        w = panel.width - 28
        y = panel.y + 12

        # 1. Controller Selection
        draw_text(self.screen, "CONTROLLER / AGENT", (x, y), size=11, bold=True, color=TEXT_MUTED)
        y += 20
        modes = [
            ("ctrl:human", "Human Play", "human"),
            ("ctrl:value_iteration", "Value Iteration", "value_iteration"),
            ("ctrl:q_learning", "Q-Learning", "q_learning"),
            ("ctrl:reinforce", "REINFORCE", "reinforce"),
        ]
        bw = (w - 8) // 2
        for i, (key, label, cid) in enumerate(modes):
            r = pygame.Rect(x + (i % 2) * (bw + 8), y + (i // 2) * 38, bw, 32)
            self._add_btn(
                key,
                r,
                label,
                active=(self.controller == cid),
                accent=ALGO_COLORS[cid],
                font_size=12,
            )
        y += 82

        # Sub-selector for active controller
        if self.controller == "value_iteration":
            self._add_btn(
                "vi_replan_toggle",
                pygame.Rect(x, y, w, 30),
                f"VI Mode: {'Re-plan (Sandbox)' if self.vi_replan else 'Frozen Canonical (§6 Bonus)'}",
                active=not self.vi_replan,
                accent=ACCENT_EMERALD,
                font_size=12,
            )
        elif self.controller == "q_learning":
            q_label, _ = self._current_q_key_and_agent()
            self._add_btn("q_prev", pygame.Rect(x, y, 36, 30), "<")
            draw_card(self.screen, pygame.Rect(x + 42, y, w - 84, 30), fill=BG_CARD_ALT, radius=7)
            draw_text(
                self.screen,
                f"Q-Table: {q_label}",
                (x + w // 2, y + 15),
                size=12,
                bold=True,
                color=ACCENT_CYAN,
                align="center",
            )
            self._add_btn("q_next", pygame.Rect(x + w - 36, y, 36, 30), ">")
        elif self.controller == "reinforce":
            rf_label, _ = self._current_rf_key_and_agent()
            self._add_btn("rf_prev", pygame.Rect(x, y, 36, 30), "<")
            draw_card(self.screen, pygame.Rect(x + 42, y, w - 84, 30), fill=BG_CARD_ALT, radius=7)
            draw_text(
                self.screen,
                f"PolicyNet: {rf_label}",
                (x + w // 2, y + 15),
                size=12,
                bold=True,
                color=ACCENT_ROSE,
                align="center",
            )
            self._add_btn("rf_next", pygame.Rect(x + w - 36, y, 36, 30), ">")
        else:
            draw_card(self.screen, pygame.Rect(x, y, w, 30), fill=BG_CARD_ALT, radius=7)
            draw_text(
                self.screen,
                "Use Arrow Keys or WASD to move",
                (x + w // 2, y + 15),
                size=12,
                color=ACCENT_AMBER,
                align="center",
            )
        y += 42

        # 2. Environment Variants & Map Editor
        pygame.draw.line(self.screen, BORDER_SUBTLE, (x, y), (x + w, y), 1)
        y += 10
        draw_text(self.screen, "ENVIRONMENT VARIANT (BONUS)", (x, y), size=11, bold=True, color=TEXT_MUTED)
        y += 20
        v_items = [
            ("original_baseline", "Baseline"),
            ("variant_start_dist", "V1: Start Dist"),
            ("variant_transition_slip", "V2: Slip 20%"),
            ("variant_reward_shift", "V3: Reward C=0"),
            ("blocked_corridor", "Sandbox: Blocked (4,2)"),
        ]
        for i, (vkey, vlabel) in enumerate(v_items):
            if i < 4:
                r = pygame.Rect(x + (i % 2) * (bw + 8), y + (i // 2) * 35, bw, 29)
            else:
                r = pygame.Rect(x, y + 70, w, 29)
            self._add_btn(
                f"var:{vkey}",
                r,
                vlabel,
                active=(self.variant_key == vkey),
                accent=ACCENT_TEAL,
                font_size=12,
            )
        y += 106

        ebw = (w - 8) * 2 // 3
        cbw = w - 8 - ebw
        self._add_btn(
            "toggle_edit_obs",
            pygame.Rect(x, y, ebw, 29),
            f"Edit Walls: {'ON' if self.edit_obstacles else 'OFF'}",
            active=self.edit_obstacles,
            accent=ACCENT_AMBER,
            font_size=12,
        )
        self._add_btn(
            "clear_custom_obs",
            pygame.Rect(x + ebw + 8, y, cbw, 29),
            "Clear",
            enabled=bool(self.custom_obstacles),
            font_size=12,
        )
        y += 40

        # 3. Visual Overlays
        pygame.draw.line(self.screen, BORDER_SUBTLE, (x, y), (x + w, y), 1)
        y += 10
        draw_text(self.screen, "VISUAL OVERLAYS", (x, y), size=11, bold=True, color=TEXT_MUTED)
        y += 20
        tw = (w - 12) // 3
        self._add_btn("toggle_arrows", pygame.Rect(x, y, tw, 29), "Arrows", active=self.show_arrows, accent=ACCENT_CYAN, font_size=12)
        self._add_btn("toggle_heatmap", pygame.Rect(x + tw + 6, y, tw, 29), "Heatmap", active=self.show_heatmap, accent=ACCENT_CYAN, font_size=12)
        self._add_btn("toggle_trail", pygame.Rect(x + 2 * (tw + 6), y, tw, 29), "Trail", active=self.show_trail, accent=ACCENT_CYAN, font_size=12)
        y += 40

        # 4. Playback & Seed Controls
        pygame.draw.line(self.screen, BORDER_SUBTLE, (x, y), (x + w, y), 1)
        y += 10
        draw_text(self.screen, "PLAYBACK & EPISODE SEED", (x, y), size=11, bold=True, color=TEXT_MUTED)
        y += 20
        pw = (w - 12) // 3
        self._add_btn(
            "play_pause",
            pygame.Rect(x, y, pw, 33),
            "Pause" if self.playing else "Play",
            active=self.playing,
            accent=ACCENT_EMERALD,
            enabled=(self.controller != "human"),
        )
        self._add_btn(
            "step_once",
            pygame.Rect(x + pw + 6, y, pw, 33),
            "Step",
            enabled=(self.controller != "human" and not (self.terminated or self.truncated)),
        )
        self._add_btn("reset_ep", pygame.Rect(x + 2 * (pw + 6), y, pw, 33), "Reset")
        y += 41

        # Speed selector
        sw = (w - 4 * 6) // 5
        for idx, sp in enumerate(SPEED_OPTIONS):
            self._add_btn(
                f"speed:{idx}",
                pygame.Rect(x + idx * (sw + 6), y, sw, 27),
                f"{sp}x",
                active=(self.speed_idx == idx),
                accent=ACCENT_PRIMARY,
                font_size=11,
            )
        y += 35

        # Seed stepper
        self._add_btn("seed_dec", pygame.Rect(x, y, 32, 28), "-")
        draw_card(self.screen, pygame.Rect(x + 38, y, w - 134, 28), fill=BG_CARD_ALT, radius=7)
        draw_text(
            self.screen,
            f"Seed: {self.episode_seed}",
            (x + 38 + (w - 134) // 2, y + 14),
            size=12,
            mono=True,
            color=TEXT_PRIMARY,
            align="center",
        )
        self._add_btn("seed_inc", pygame.Rect(x + w - 90, y, 32, 28), "+")
        self._add_btn("seed_rand", pygame.Rect(x + w - 52, y, 52, 28), "Rand", font_size=11)

    def _draw_grid_board(self, center: pygame.Rect) -> None:
        draw_card(self.screen, center)
        _, _, mask = GridworldEnv.decode_state(self.state)
        accent = ALGO_COLORS.get(self.controller, ACCENT_CYAN)

        # Header info + 2D / 3D View Switcher
        title = (
            f"6x6 Gridworld Arena  |  Mask {mask:02b} "
            f"(C0: {'collected' if mask & 1 else 'active'}, C1: {'collected' if mask & 2 else 'active'})"
        )
        draw_text(self.screen, title, (center.x + 18, center.y + 13), size=14, bold=True, color=TEXT_PRIMARY)
        sub = VARIANTS[self.variant_key]["description"]
        draw_text(self.screen, sub, (center.x + 18, center.y + 35), size=11, color=TEXT_SECONDARY)

        sw_w = 64
        sw_y = center.y + 12
        self._add_btn(
            "view:2d",
            pygame.Rect(center.right - 2 * sw_w - 20, sw_y, sw_w, 28),
            "2D",
            active=(self.view_mode == "2d"),
            accent=ACCENT_CYAN,
            font_size=12,
        )
        self._add_btn(
            "view:3d",
            pygame.Rect(center.right - sw_w - 14, sw_y, sw_w, 28),
            "3D",
            active=(self.view_mode == "3d"),
            accent=ACCENT_PRIMARY,
            font_size=12,
        )

        # Compute min/max cell values for current mask heatmap (shared by 2D & 3D)
        walkable_vals: List[float] = []
        cell_vals: Dict[Tuple[int, int], float] = {}
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                if (r, c) in self.env.obstacles or (r, c) == GOAL_POS:
                    continue
                sid = GridworldEnv.encode_state(r, c, mask)
                val = self._cell_scalar_value(sid)
                cell_vals[(r, c)] = val
                walkable_vals.append(val)
        vmin = min(walkable_vals) if walkable_vals else 0.0
        vmax = max(walkable_vals) if walkable_vals else 1.0

        if self.view_mode == "3d":
            vp = pygame.Rect(center.x + 14, center.y + 58, center.width - 28, center.height - 104)
            self.viewport_3d = vp
            self.renderer_3d.render(
                surface=self.screen,
                viewport=vp,
                env=self.env,
                state_id=self.state,
                anim_pos=self.anim_pos,
                controller=self.controller,
                accent=accent,
                show_heatmap=self.show_heatmap,
                show_arrows=self.show_arrows,
                show_trail=self.show_trail,
                trail=self.trail,
                cell_vals=cell_vals,
                vmin=vmin,
                vmax=vmax,
                greedy_action_fn=self._greedy_action_for_state,
                collision_flash=self.collision_flash,
                edit_obstacles=self.edit_obstacles,
                mouse_pos=pygame.mouse.get_pos(),
            )

            # Bottom 3D camera controls bar
            bar_y = vp.bottom + 8
            bx = vp.x
            cam = self.renderer_3d.camera
            presets = [
                ("cam:hero", "Hero", "hero", 56),
                ("cam:iso", "Iso", "iso", 46),
                ("cam:low", "Low", "low", 46),
                ("cam:top3d", "Top", "top3d", 46),
            ]
            for pkey, plabel, pname, pw in presets:
                self._add_btn(
                    pkey,
                    pygame.Rect(bx, bar_y, pw, 26),
                    plabel,
                    active=(not cam.auto_orbit and cam.preset_name == pname),
                    accent=ACCENT_PRIMARY,
                    font_size=11,
                )
                bx += pw + 5
            self._add_btn(
                "cam:orbit",
                pygame.Rect(bx, bar_y, 62, 26),
                "Orbit",
                active=cam.auto_orbit,
                accent=ACCENT_TEAL,
                font_size=11,
            )
            bx += 70

            for akey, alabel in (("cam:rot_l", "<"), ("cam:rot_r", ">"), ("cam:zoom_out", "-"), ("cam:zoom_in", "+")):
                self._add_btn(akey, pygame.Rect(bx, bar_y, 28, 26), alabel, font_size=12)
                bx += 32

            hint_txt = "Drag/Q/E: Orbit • Wheel: Zoom"
            if vp.right - bx >= 150:
                draw_text(self.screen, hint_txt, (vp.right - 2, bar_y + 13), size=11, color=TEXT_MUTED, align="midright")
            return

        board_pad_top = 74
        avail_w = center.width - 56
        avail_h = center.height - board_pad_top - 32
        cell_size = max(48, min(avail_w // GRID_COLS, avail_h // GRID_ROWS))
        grid_w = cell_size * GRID_COLS
        grid_h = cell_size * GRID_ROWS
        gx = center.x + (center.width - grid_w) // 2 + 8
        gy = center.y + board_pad_top + (avail_h - grid_h) // 2

        # Coordinate labels
        for c in range(GRID_COLS):
            draw_text(
                self.screen,
                f"c{c}",
                (gx + c * cell_size + cell_size // 2, gy - 12),
                size=11,
                mono=True,
                color=TEXT_MUTED,
                align="center",
            )
        for r in range(GRID_ROWS):
            draw_text(
                self.screen,
                f"r{r}",
                (gx - 14, gy + r * cell_size + cell_size // 2),
                size=11,
                mono=True,
                color=TEXT_MUTED,
                align="center",
            )

        # Draw 6x6 cells
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                pos = (r, c)
                rect = pygame.Rect(gx + c * cell_size + 3, gy + r * cell_size + 3, cell_size - 6, cell_size - 6)
                self.grid_cell_rects[pos] = rect

                if pos in self.env.obstacles:
                    is_custom = pos not in OBSTACLES
                    fill = TILE_CUSTOM_OBS if is_custom else TILE_OBSTACLE
                    border = ACCENT_AMBER if is_custom else (55, 65, 85)
                    pygame.draw.rect(self.screen, fill, rect, border_radius=9)
                    pygame.draw.rect(self.screen, border, rect, width=2 if is_custom else 1, border_radius=9)
                    # Subtle diagonal hatch bars
                    pygame.draw.line(
                        self.screen,
                        border,
                        (rect.left + 10, rect.bottom - 10),
                        (rect.right - 10, rect.top + 10),
                        2,
                    )
                    draw_text(self.screen, "X", rect.center, size=15, bold=True, color=TEXT_MUTED, align="center")
                    continue

                if pos == GOAL_POS:
                    fill = TILE_GOAL
                elif self.show_heatmap and pos in cell_vals:
                    norm = (cell_vals[pos] - vmin) / (vmax - vmin + 1e-9)
                    fill = lerp_color(TILE_BASE, heatmap_color(norm), 0.72)
                elif pos == START_POS:
                    fill = TILE_START
                else:
                    fill = TILE_BASE

                pygame.draw.rect(self.screen, fill, rect, border_radius=9)
                pygame.draw.rect(self.screen, TILE_GRID_LINE, rect, width=1, border_radius=9)

                # Tile badges (Start, Goal, Collectibles)
                if pos == START_POS:
                    draw_pill(self.screen, "S", (rect.x + 6, rect.y + 6), (37, 99, 235), size=10, pad_x=6, pad_y=2)
                if pos == GOAL_POS:
                    cx, cy = rect.center
                    pygame.draw.circle(self.screen, ACCENT_EMERALD, (cx, cy), cell_size // 4, width=2)
                    pygame.draw.circle(self.screen, (167, 243, 208), (cx, cy), cell_size // 8)
                    draw_pill(self.screen, "GOAL", (rect.x + 6, rect.y + 6), (6, 95, 70), size=10, pad_x=6, pad_y=2)
                elif pos in COLLECTIBLES:
                    cid = COLLECTIBLES[pos]
                    bit = 1 << cid
                    collected_already = bool(mask & bit)
                    cx, cy = rect.center
                    rad = max(9, cell_size // 6)
                    diamond = [(cx, cy - rad), (cx + rad, cy), (cx, cy + rad), (cx - rad, cy)]
                    if not collected_already:
                        c_rew = float(self.env.collectible_reward)
                        c_fill = ACCENT_AMBER if c_rew > 0 else (168, 162, 158)
                        c_edge = (254, 243, 199) if c_rew > 0 else (214, 211, 209)
                        c_pill_bg = (146, 64, 14) if c_rew > 0 else (71, 85, 105)
                        pygame.draw.polygon(self.screen, c_fill, diamond)
                        pygame.draw.polygon(self.screen, c_edge, diamond, width=2)
                        draw_pill(
                            self.screen,
                            f"C{cid} +{c_rew:g}",
                            (rect.x + 5, rect.y + 5),
                            c_pill_bg,
                            size=10,
                            pad_x=5,
                            pad_y=2,
                        )
                    else:
                        pygame.draw.polygon(self.screen, TEXT_MUTED, diamond, width=1)
                        draw_text(self.screen, f"C{cid} ok", (rect.x + 6, rect.y + 5), size=10, color=TEXT_MUTED)

                # Policy arrow overlay
                if self.show_arrows and pos != GOAL_POS and self.controller != "human":
                    sid = GridworldEnv.encode_state(r, c, mask)
                    act = self._greedy_action_for_state(sid)
                    dr, dc = ACTION_DELTAS[act]
                    arrow_col = lerp_color(accent, (255, 255, 255), 0.35)
                    draw_vector_arrow(self.screen, rect.center, dr, dc, cell_size * 0.44, arrow_col, width=3)

                # Numeric heatmap value readout
                if self.show_heatmap and pos in cell_vals:
                    draw_text(
                        self.screen,
                        f"{cell_vals[pos]:.2f}",
                        (rect.right - 5, rect.bottom - 4),
                        size=10,
                        mono=True,
                        color=(226, 232, 240),
                        align="bottomright",
                    )

        # Breadcrumb path trail
        if self.show_trail and len(self.trail) >= 2:
            pts = [
                (
                    int(gx + c * cell_size + cell_size * 0.5),
                    int(gy + r * cell_size + cell_size * 0.5),
                )
                for r, c in self.trail
            ]
            pygame.draw.lines(self.screen, lerp_color(accent, (255, 255, 255), 0.2), False, pts, width=3)
            for p in pts[:-1]:
                pygame.draw.circle(self.screen, accent, p, 4)

        # Smooth animated Agent token
        ax = int(gx + (self.anim_pos[1] + 0.5) * cell_size)
        ay = int(gy + (self.anim_pos[0] + 0.5) * cell_size)
        agent_rad = max(13, int(cell_size * 0.25))
        if self.collision_flash > 0.0:
            flash_col = lerp_color(accent, ACCENT_ROSE, self.collision_flash)
            pygame.draw.circle(self.screen, ACCENT_ROSE, (ax, ay), agent_rad + 7, width=3)
        else:
            flash_col = accent
        pygame.draw.circle(self.screen, lerp_color(flash_col, (0, 0, 0), 0.45), (ax, ay + 2), agent_rad + 2)
        pygame.draw.circle(self.screen, flash_col, (ax, ay), agent_rad)
        pygame.draw.circle(self.screen, (255, 255, 255), (ax, ay), agent_rad, width=2)
        draw_text(self.screen, "A", (ax, ay), size=13, bold=True, color=BG_CANVAS, align="center")

    def _draw_arena_telemetry(self, panel: pygame.Rect) -> None:
        draw_card(self.screen, panel)
        x = panel.x + 16
        w = panel.width - 32
        y = panel.y + 14

        draw_text(self.screen, "EPISODE TELEMETRY", (x, y), size=11, bold=True, color=TEXT_MUTED)
        if self.terminated:
            draw_pill(self.screen, "GOAL REACHED", (x + w, y - 2), ACCENT_EMERALD, fg=BG_CANVAS, align="topright")
        elif self.truncated:
            draw_pill(self.screen, "TRUNCATED (60)", (x + w, y - 2), ACCENT_ROSE, align="topright")
        elif self.last_collision:
            draw_pill(self.screen, "COLLISION!", (x + w, y - 2), ACCENT_ROSE, align="topright")
        elif self.last_slipped:
            draw_pill(self.screen, "SLIPPED!", (x + w, y - 2), ACCENT_AMBER, fg=BG_CANVAS, align="topright")
        else:
            draw_pill(self.screen, "ACTIVE", (x + w, y - 2), BG_CARD_ALT, fg=ACCENT_CYAN, align="topright")
        y += 28

        # Step progress bar
        prog_bg = pygame.Rect(x, y, w, 10)
        pygame.draw.rect(self.screen, BG_CARD_ALT, prog_bg, border_radius=5)
        frac = min(1.0, self.steps / float(max(1, self.env.max_steps)))
        if frac > 0:
            prog_fg = pygame.Rect(x, y, max(8, int(w * frac)), 10)
            pygame.draw.rect(self.screen, ALGO_COLORS.get(self.controller, ACCENT_CYAN), prog_fg, border_radius=5)
        y += 18

        r, c, mask = GridworldEnv.decode_state(self.state)
        last_act_str = ACTION_NAMES[self.last_action] if self.last_action is not None else "—"
        kpis = [
            ("Total Reward", f"{self.total_reward:+.2f}", ACCENT_EMERALD if self.total_reward >= 0 else ACCENT_ROSE),
            ("Step / Horizon", f"{self.steps} / {self.env.max_steps}", TEXT_PRIMARY),
            ("Last Action / R", f"{last_act_str} ({self.last_reward:+.1f})", TEXT_SECONDARY),
            ("State ID & Tuple", f"{self.state}  ({r},{c},{mask:02b})", ACCENT_CYAN),
            ("Collectibles", f"{self.collectibles_count} / 2", ACCENT_AMBER),
            ("Collisions", f"{self.collisions}", ACCENT_ROSE if self.collisions else TEXT_SECONDARY),
        ]
        kw = (w - 10) // 2
        kh = 52
        for idx, (k_title, k_val, k_col) in enumerate(kpis):
            kr = pygame.Rect(x + (idx % 2) * (kw + 10), y + (idx // 2) * (kh + 8), kw, kh)
            draw_card(self.screen, kr, fill=BG_CARD_ALT, radius=8)
            draw_text(self.screen, k_title, (kr.x + 10, kr.y + 7), size=11, color=TEXT_MUTED)
            draw_text(self.screen, k_val, (kr.x + 10, kr.y + 26), size=14, bold=True, mono=True, color=k_col)
        y += 3 * (kh + 8) + 10

        # Action preference bar chart for current state
        pygame.draw.line(self.screen, BORDER_SUBTLE, (x, y), (x + w, y), 1)
        y += 12
        scores, unit = self._action_scores_for_state(self.state)
        draw_text(self.screen, f"CURRENT STATE ACTION VALUES ({unit})", (x, y), size=11, bold=True, color=TEXT_MUTED)
        y += 22

        best_a = int(np.argmax(scores))
        s_min, s_max = min(scores), max(scores)
        is_prob = unit.startswith(("pi", "π"))
        bar_area_w = w - 140
        for act in range(NUM_ACTIONS):
            row_y = y + act * 34
            is_best = act == best_a
            draw_text(
                self.screen,
                f"{act}:{ACTION_NAMES[act]:<5}",
                (x, row_y + 11),
                size=12,
                bold=is_best,
                mono=True,
                color=TEXT_PRIMARY if is_best else TEXT_SECONDARY,
                align="midleft",
            )
            track = pygame.Rect(x + 76, row_y + 3, bar_area_w, 18)
            pygame.draw.rect(self.screen, BG_CARD_ALT, track, border_radius=5)
            if is_prob:
                norm = max(0.0, min(1.0, scores[act]))
            else:
                norm = 0.5 if abs(s_max - s_min) < 1e-9 else (scores[act] - s_min) / (s_max - s_min)
            fill_w = max(6, int(track.width * max(0.04, norm)))
            bar_col = ALGO_COLORS.get(self.controller, ACCENT_CYAN) if is_best else (68, 84, 118)
            pygame.draw.rect(
                self.screen,
                bar_col,
                pygame.Rect(track.x, track.y, fill_w, track.height),
                border_radius=5,
            )
            val_txt = f"{scores[act]*100:5.1f}%" if is_prob else f"{scores[act]:+6.2f}"
            draw_text(
                self.screen,
                val_txt,
                (x + w, row_y + 11),
                size=12,
                mono=True,
                bold=is_best,
                color=TEXT_PRIMARY if is_best else TEXT_SECONDARY,
                align="midright",
            )
        y += 4 * 34 + 12

        # Quick 20-episode evaluation button & result box
        pygame.draw.line(self.screen, BORDER_SUBTLE, (x, y), (x + w, y), 1)
        y += 12
        self._add_btn(
            "arena_eval20",
            pygame.Rect(x, y, w, 34),
            "Run 20-Episode Batch Eval on This Map",
            accent=ACCENT_TEAL,
            enabled=(self.controller != "human"),
        )
        y += 42
        box = pygame.Rect(x, y, w, max(54, panel.bottom - y - 14))
        draw_card(self.screen, box, fill=BG_CARD_ALT, radius=8)
        if self.batch_eval_summary is None:
            draw_text(
                self.screen,
                "Click above to evaluate 20 held-out seeds",
                (box.centerx, box.centery - 9),
                size=11,
                color=TEXT_MUTED,
                align="center",
            )
            draw_text(
                self.screen,
                "on the active variant & custom walls.",
                (box.centerx, box.centery + 9),
                size=11,
                color=TEXT_MUTED,
                align="center",
            )
        else:
            s = self.batch_eval_summary
            draw_text(
                self.screen,
                f"Success: {s['success_rate']*100:.0f}%   |   Mean Reward: {s['mean_reward']:+.2f}",
                (box.x + 12, box.y + 14),
                size=12,
                bold=True,
                color=ACCENT_EMERALD if s["success_rate"] >= 0.9 else ACCENT_AMBER,
            )
            draw_text(
                self.screen,
                f"Steps: {s['mean_length']:.1f}  |  Collect: {s['mean_collectibles']:.2f}  |  Collisions: {s['mean_collisions']:.2f}",
                (box.x + 12, box.y + 36),
                size=11,
                mono=True,
                color=TEXT_SECONDARY,
            )

    # ------------------------------------------------------------------ Tab 2: Live Training Lab
    def _draw_train_tab(self, area: pygame.Rect) -> None:
        left_w = 356
        gap = 16
        left_rect = pygame.Rect(area.x, area.y, left_w, area.height)
        right_rect = pygame.Rect(left_rect.right + gap, area.y, area.width - left_w - gap, area.height)

        draw_card(self.screen, left_rect)
        x = left_rect.x + 16
        w = left_rect.width - 32
        y = left_rect.y + 14

        draw_text(self.screen, "ALGORITHM TO TRAIN", (x, y), size=11, bold=True, color=TEXT_MUTED)
        y += 20
        algos = [
            ("talgo:value_iteration", "Value Iteration", "value_iteration"),
            ("talgo:q_learning", "Tabular Q-Learning", "q_learning"),
            ("talgo:reinforce", "REINFORCE (PyTorch)", "reinforce"),
        ]
        for key, label, aid in algos:
            self._add_btn(
                key,
                pygame.Rect(x, y, w, 33),
                label,
                active=(self.train_algo == aid),
                accent=ALGO_COLORS[aid],
                enabled=not self.is_training,
            )
            y += 39

        y += 4
        draw_text(self.screen, "TRAINING ENVIRONMENT", (x, y), size=11, bold=True, color=TEXT_MUTED)
        y += 20
        tvars = [
            ("canonical", "Canonical"),
            ("slip_10", "Slip 10%"),
            ("blocked_corridor", "Blocked (4,2)"),
        ]
        tvw = (w - 12) // 3
        for idx, (vk, vl) in enumerate(tvars):
            self._add_btn(
                f"tvar:{vk}",
                pygame.Rect(x + idx * (tvw + 6), y, tvw, 29),
                vl,
                active=(self.train_variant == vk),
                accent=ACCENT_TEAL,
                enabled=not self.is_training,
                font_size=11,
            )
        y += 42

        pygame.draw.line(self.screen, BORDER_SUBTLE, (x, y), (x + w, y), 1)
        y += 12
        draw_text(self.screen, "HYPERPARAMETERS", (x, y), size=11, bold=True, color=TEXT_MUTED)
        y += 22

        rows = []
        if self.train_algo != "value_iteration":
            rows.append(("Episodes", f"{EPISODE_CHOICES[self.ep_idx]}", "ep_dec", "ep_inc"))
        if self.train_algo == "q_learning":
            rows.append(("Alpha (LR)", f"{ALPHA_CHOICES[self.alpha_idx]:.2f}", "lr_dec", "lr_inc"))
            rows.append(("Eps Decay", f"{DECAY_CHOICES[self.decay_idx]:.3f}", "aux_dec", "aux_inc"))
        elif self.train_algo == "reinforce":
            rows.append(("Adam LR", f"{LR_CHOICES[self.lr_idx]:g}", "lr_dec", "lr_inc"))
        else:
            rows.append(("Theta (θ)", f"{THETA_CHOICES[self.theta_idx]:g}", "aux_dec", "aux_inc"))
        rows.append(("Gamma (γ)", f"{GAMMA_CHOICES[self.gamma_idx]:.3f}", "gamma_dec", "gamma_inc"))
        rows.append(("Train Seed", f"{self.train_seed}", "tseed_dec", "tseed_inc"))

        for r_label, r_val, dec_k, inc_k in rows:
            draw_text(self.screen, r_label, (x, y + 15), size=13, color=TEXT_SECONDARY, align="midleft")
            self._add_btn(dec_k, pygame.Rect(x + w - 156, y, 32, 30), "-", enabled=not self.is_training)
            val_box = pygame.Rect(x + w - 118, y, 80, 30)
            draw_card(self.screen, val_box, fill=BG_CARD_ALT, radius=7)
            draw_text(self.screen, r_val, val_box.center, size=13, bold=True, mono=True, align="center")
            self._add_btn(inc_k, pygame.Rect(x + w - 32, y, 32, 30), "+", enabled=not self.is_training)
            y += 38

        y += 10
        pygame.draw.line(self.screen, BORDER_SUBTLE, (x, y), (x + w, y), 1)
        y += 14
        self._add_btn(
            "train_start_stop",
            pygame.Rect(x, y, w, 40),
            "Stop Training" if self.is_training else "Start Live Training",
            active=True,
            accent=ACCENT_ROSE if self.is_training else ACCENT_EMERALD,
            font_size=14,
        )
        y += 48
        self._add_btn(
            "train_deploy",
            pygame.Rect(x, y, w, 35),
            "Deploy Trained Agent to Arena  ->",
            accent=ACCENT_PRIMARY,
            enabled=(self.live_agent is not None and not self.is_training),
        )
        y += 42
        self._add_btn(
            "train_save",
            pygame.Rect(x, y, w, 33),
            "Save Checkpoint to results/checkpoints/",
            accent=ACCENT_CYAN,
            enabled=(self.live_agent is not None and not self.is_training),
            font_size=12,
        )

        # Right side: progress banner + 2 real-time charts
        draw_card(self.screen, right_rect)
        rx = right_rect.x + 18
        rw = right_rect.width - 36
        ry = right_rect.y + 14

        status_card = pygame.Rect(rx, ry, rw, 84)
        draw_card(self.screen, status_card, fill=BG_CARD_ALT, radius=10)
        algo_col = ALGO_COLORS[self.train_algo]
        if self.train_algo == "value_iteration":
            prog_txt = (
                f"Value Iteration  •  Converged in {len(self.live_deltas)} iterations ({self.train_elapsed*1000:.2f} ms)"
                if self.live_deltas
                else "Value Iteration  •  Press Start Live Training to solve P[s][a]"
            )
            frac = 1.0 if self.live_deltas else 0.0
        else:
            total_eps = max(1, self.train_target_eps or EPISODE_CHOICES[self.ep_idx])
            frac = min(1.0, self.train_ep_cursor / float(total_eps))
            prog_txt = (
                f"{ALGO_TITLES.get(self.train_algo, self.train_algo)}  •  "
                f"Episode {self.train_ep_cursor}/{total_eps}  •  Elapsed {self.train_elapsed:.1f}s"
            )
        draw_text(self.screen, prog_txt, (status_card.x + 14, status_card.y + 12), size=14, bold=True, color=TEXT_PRIMARY)

        pbar = pygame.Rect(status_card.x + 14, status_card.y + 38, rw - 28, 10)
        pygame.draw.rect(self.screen, BG_CANVAS, pbar, border_radius=5)
        if frac > 0:
            pygame.draw.rect(
                self.screen,
                algo_col,
                pygame.Rect(pbar.x, pbar.y, max(8, int(pbar.width * frac)), pbar.height),
                border_radius=5,
            )

        if self.live_eval_result is not None:
            ev = self.live_eval_result
            sr = float(ev["success_rate"])
            ev_col = ACCENT_EMERALD if sr >= 0.9 else (ACCENT_AMBER if sr >= 0.4 else ACCENT_ROSE)
            eval_line = (
                f"100-Episode Held-Out Greedy Eval:  Success = {sr*100:.0f}%   |   "
                f"Mean Reward = {ev['mean_reward']:+.2f}   |   Steps = {ev['mean_length']:.1f}   |   "
                f"Collectibles = {ev['mean_collectibles']:.2f}"
            )
            draw_text(self.screen, eval_line, (status_card.x + 14, status_card.y + 56), size=12, bold=True, color=ev_col)
        else:
            draw_text(
                self.screen,
                "Held-out evaluation (seeds 10000..10099) runs automatically when training completes.",
                (status_card.x + 14, status_card.y + 56),
                size=12,
                color=TEXT_MUTED,
            )
        ry += 98

        chart_h = (right_rect.bottom - ry - 26) // 2
        top_chart = pygame.Rect(rx, ry, rw, chart_h)
        bot_chart = pygame.Rect(rx, ry + chart_h + 12, rw, chart_h)

        if self.train_algo == "value_iteration":
            pos_deltas = [d for d in self.live_deltas if d > 0]
            draw_line_chart(
                self.screen,
                top_chart,
                [(pos_deltas, ACCENT_EMERALD, "max |V_new - V_old|", 3)],
                title="Value Iteration Convergence (Bellman Residual, Log10 Scale)",
                log_y=True,
            )
            v_vals = list(self.live_agent.V) if isinstance(self.live_agent, ValueIterationAgent) else []
            draw_line_chart(
                self.screen,
                bot_chart,
                [(v_vals, ACCENT_CYAN, "V*(state_id)", 2)],
                title="Converged Optimal Value Function V*(s) Across All 144 State IDs",
            )
        else:
            smooth_r = list(rolling_mean(self.live_rewards, 50)) if self.live_rewards else []
            smooth_s = list(rolling_mean(self.live_success, 100)) if self.live_success else []
            draw_line_chart(
                self.screen,
                top_chart,
                [
                    (self.live_rewards, lerp_color(BG_CANVAS, algo_col, 0.38), "Raw", 1),
                    (smooth_r, algo_col, "50-ep Moving Avg", 2),
                ],
                title="Live Training Episode Reward",
            )
            draw_line_chart(
                self.screen,
                bot_chart,
                [(smooth_s, ACCENT_EMERALD, "100-ep Rolling Success Rate", 2)],
                title="Live Goal-Reaching Success Rate (0.0 – 1.0)",
                y_bounds=(-0.03, 1.05),
            )

    # ------------------------------------------------------------------ Tab 3: Benchmark & Figures
    def _draw_results_tab(self, area: pygame.Rect) -> None:
        draw_card(self.screen, area)
        x = area.x + 18
        w = area.width - 36
        y = area.y + 14

        self._add_btn(
            "rsub:figures",
            pygame.Rect(x, y, 220, 32),
            "Figures Gallery (10 Plots)",
            active=(self.results_subview == "figures"),
            accent=ACCENT_PRIMARY,
        )
        self._add_btn(
            "rsub:canonical",
            pygame.Rect(x + 230, y, 220, 32),
            "Canonical 5-Seed Summary",
            active=(self.results_subview == "canonical"),
            accent=ACCENT_CYAN,
        )
        self._add_btn(
            "rsub:bonus",
            pygame.Rect(x + 460, y, 240, 32),
            "Bonus Robustness (§6 Table)",
            active=(self.results_subview == "bonus"),
            accent=ACCENT_TEAL,
        )
        self._add_btn(
            "reload_results",
            pygame.Rect(x + w - 160, y, 160, 32),
            "Reload from Disk",
            font_size=12,
        )
        y += 46

        body = pygame.Rect(x, y, w, area.bottom - y - 16)
        if self.results_subview == "figures":
            self._draw_figures_gallery(body)
        elif self.results_subview == "canonical":
            self._draw_canonical_table(body)
        else:
            self._draw_bonus_table(body)

    def _draw_figures_gallery(self, body: pygame.Rect) -> None:
        side_w = 276
        side = pygame.Rect(body.x, body.y, side_w, body.height)
        viewer = pygame.Rect(side.right + 14, body.y, body.width - side_w - 14, body.height)
        draw_card(self.screen, side, fill=BG_CARD_ALT, radius=10)
        draw_card(self.screen, viewer, fill=BG_CARD_ALT, radius=10)

        sy = side.y + 12
        draw_text(self.screen, "300-DPI EXPERIMENT FIGURES", (side.x + 12, sy), size=11, bold=True, color=TEXT_MUTED)
        sy += 22
        for idx, (fname, flabel) in enumerate(FIGURE_CATALOG):
            exists = (self.results_dir / "figures" / fname).exists()
            self._add_btn(
                f"fig:{idx}",
                pygame.Rect(side.x + 10, sy + idx * 38, side_w - 20, 32),
                flabel,
                active=(self.selected_fig_idx == idx),
                accent=ACCENT_PRIMARY,
                enabled=exists,
                font_size=12,
            )

        fname, flabel = FIGURE_CATALOG[self.selected_fig_idx]
        fpath = self.results_dir / "figures" / fname
        draw_text(
            self.screen,
            f"{flabel}   ({fname})",
            (viewer.x + 16, viewer.y + 12),
            size=14,
            bold=True,
            color=TEXT_PRIMARY,
        )
        canvas = pygame.Rect(viewer.x + 14, viewer.y + 40, viewer.width - 28, viewer.height - 54)
        pygame.draw.rect(self.screen, (255, 255, 255), canvas, border_radius=8)
        if not fpath.exists():
            draw_text(self.screen, f"Missing: {fpath}", canvas.center, size=14, color=ACCENT_ROSE, align="center")
            return

        cache_key = (fname, (canvas.width, canvas.height))
        if cache_key not in self._fig_cache:
            raw_img = pygame.image.load(str(fpath)).convert_alpha()
            iw, ih = raw_img.get_size()
            scale = min((canvas.width - 16) / float(iw), (canvas.height - 16) / float(ih))
            nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
            self._fig_cache[cache_key] = pygame.transform.smoothscale(raw_img, (nw, nh))
        scaled = self._fig_cache[cache_key]
        img_rect = scaled.get_rect(center=canvas.center)
        self.screen.blit(scaled, img_rect)

    def _draw_canonical_table(self, body: pygame.Rect) -> None:
        draw_card(self.screen, body, fill=BG_CARD_ALT, radius=10)
        draw_text(
            self.screen,
            "Canonical 6×6 Gridworld — Held-Out Evaluation Summary (Seeds 10000..10099, Greedy Policies)",
            (body.x + 16, body.y + 14),
            size=14,
            bold=True,
        )
        headers = [
            "Algorithm",
            "Runs",
            "Mean Reward",
            "Success Rate",
            "Mean Steps",
            "Collectibles",
            "Collisions",
            "Train Time (s)",
            "Eps -> 90% Succ",
        ]
        cols = [0.00, 0.16, 0.23, 0.37, 0.50, 0.61, 0.72, 0.81, 0.91]
        tx, tw = body.x + 16, body.width - 32
        hy = body.y + 52
        for h_txt, cf in zip(headers, cols):
            draw_text(self.screen, h_txt, (tx + int(tw * cf), hy), size=12, bold=True, color=ACCENT_CYAN)
        pygame.draw.line(self.screen, BORDER_SUBTLE, (tx, hy + 22), (tx + tw, hy + 22), 1)

        for idx, r in enumerate(self.canonical_rows):
            ry = hy + 34 + idx * 44
            if idx % 2 == 1:
                pygame.draw.rect(self.screen, BG_CARD, pygame.Rect(tx - 6, ry - 6, tw + 12, 36), border_radius=6)
            ep90 = r.get("episodes_to_90pct_success_mean", float("nan"))
            ep90_txt = "n/a (DP)" if (isinstance(ep90, float) and math.isnan(ep90)) else f"{ep90:.0f} ± {r['episodes_to_90pct_success_std']:.0f}"
            vals = [
                str(r["algorithm"]),
                f"{int(r['n_runs'])}",
                f"{r['mean_reward_mean']:.2f} ± {r['mean_reward_std']:.2f}",
                f"{r['success_rate_mean']*100:.0f}% ± {r['success_rate_std']*100:.0f}%",
                f"{r['mean_length_mean']:.1f} ± {r['mean_length_std']:.1f}",
                f"{r['mean_collectibles_mean']:.2f} ± {r['mean_collectibles_std']:.2f}",
                f"{r['mean_collisions_mean']:.2f}",
                f"{r['train_time_sec_mean']:.3f}",
                ep90_txt,
            ]
            for v_txt, cf in zip(vals, cols):
                draw_text(self.screen, v_txt, (tx + int(tw * cf), ry), size=12, mono=True, color=TEXT_PRIMARY)

    def _draw_bonus_table(self, body: pygame.Rect) -> None:
        draw_card(self.screen, body, fill=BG_CARD_ALT, radius=10)
        draw_text(
            self.screen,
            "Section 6 Bonus Robustness — Frozen Policies Across 3 Single-Factor Variants (5 Seeds x 100 Eps = 500 Eps/Cond)",
            (body.x + 16, body.y + 12),
            size=13,
            bold=True,
        )
        headers = [
            "Condition",
            "Frozen Method",
            "Return (Mean ± Std)",
            "95% CI",
            "Δ Return",
            "Success Rate",
            "Δ Succ",
            "Rank",
        ]
        cols = [0.00, 0.19, 0.35, 0.54, 0.64, 0.74, 0.86, 0.94]
        tx, tw = body.x + 16, body.width - 32
        hy = body.y + 44
        for h_txt, cf in zip(headers, cols):
            draw_text(self.screen, h_txt, (tx + int(tw * cf), hy), size=11, bold=True, color=ACCENT_TEAL)
        pygame.draw.line(self.screen, BORDER_SUBTLE, (tx, hy + 19), (tx + tw, hy + 19), 1)

        row_h = max(28, min(38, (body.height - 82) // max(1, len(self.bonus_rows))))
        for idx, r in enumerate(self.bonus_rows):
            ry = hy + 28 + idx * row_h
            if idx % 2 == 1:
                pygame.draw.rect(self.screen, BG_CARD, pygame.Rect(tx - 4, ry - 4, tw + 8, row_h - 4), border_radius=5)
            succ = float(r["success_rate_mean"])
            s_col = ACCENT_EMERALD if succ >= 0.95 else (ACCENT_AMBER if succ >= 0.5 else ACCENT_ROSE)
            d_ret = float(r.get("delta_reward", 0.0))
            d_col = ACCENT_EMERALD if d_ret >= 0.0 else (ACCENT_AMBER if d_ret > -3.0 else ACCENT_ROSE)
            ci_val = float(r.get("mean_reward_ci95_half", 0.0))
            if ci_val == 0.0:
                ci_val = float(r.get("pooled_mean_reward_ci95_half", 0.0))
            rank_r = int(r.get("rank_reward", 0))
            vals = [
                (str(r.get("variant_short_label", r["variant_label"])), TEXT_PRIMARY),
                (ALGO_TITLES.get(str(r["algorithm"]), str(r["algorithm"])), TEXT_SECONDARY),
                (f"{float(r['mean_reward_mean']):+6.2f} ± {float(r['mean_reward_std']):5.2f}", TEXT_PRIMARY),
                (f"±{ci_val:4.2f}", TEXT_MUTED),
                (f"{d_ret:+6.2f}", d_col),
                (f"{succ*100:5.1f}% ± {float(r['success_rate_std'])*100:4.1f}%", s_col),
                (f"{float(r.get('delta_success_pp', 0.0)):+5.1f}pp", s_col),
                (f"#{rank_r}", ACCENT_CYAN if rank_r == 1 else TEXT_SECONDARY),
            ]
            for (v_txt, col), cf in zip(vals, cols):
                draw_text(self.screen, v_txt, (tx + int(tw * cf), ry), size=11, mono=True, color=col)

    # ------------------------------------------------------------------ main loop
    def close(self) -> None:
        clear_font_cache()
        self._fig_cache.clear()
        pygame.quit()

    def run(self, max_frames: Optional[int] = None) -> None:
        frames = 0
        try:
            while self.running:
                dt = min(0.05, self.clock.tick(120) / 1000.0)
                self.process_events()
                self.update(dt)
                self.render()
                frames += 1
                if max_frames is not None and frames >= max_frames:
                    break
        finally:
            self.close()


def launch_gui() -> None:
    app = GridworldStudioApp()
    app.run()
