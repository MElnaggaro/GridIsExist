"""End-to-end integration tests for Issue #7: agents, saved results, variants, and Pygame GUI."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from src.agents import QLearningAgent, REINFORCEAgent, ValueIterationAgent
from src.env import (
    GOAL_POS,
    NUM_ACTIONS,
    NUM_STATES,
    START_POS,
    VARIANTS,
    GridworldEnv,
    VariantGridworldEnv,
    make_env,
)
from src.eval.evaluate import evaluate_agent
from src.eval.metrics import read_csv_rows

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def test_package_exports_and_common_mdp_contract() -> None:
    env = GridworldEnv()
    assert env.num_states == NUM_STATES == 144
    assert env.num_actions == NUM_ACTIONS == 4

    vi = ValueIterationAgent(env=env)
    ql = QLearningAgent()
    rf = REINFORCEAgent(seed=0)

    assert vi.num_states == ql.n_states == 144
    assert vi.num_actions == ql.n_actions == 4
    state, _ = env.reset(seed=0)
    vi.solve()
    for a in (vi.select_action(state), ql.select_action(state, explore=False), rf.select_action(state, deterministic=True)):
        assert a in (0, 1, 2, 3)


def test_saved_checkpoints_and_results_load_cleanly() -> None:
    ckpt_dir = RESULTS / "checkpoints"
    assert (RESULTS / "comparison_summary.csv").exists()
    assert (RESULTS / "eval_per_seed.csv").exists()
    assert (RESULTS / "training_curves.json").exists()
    assert (RESULTS / "bonus_robustness_summary.csv").exists()

    summary = {r["algorithm"]: r for r in read_csv_rows(RESULTS / "comparison_summary.csv")}
    assert set(summary) == {"value_iteration", "q_learning", "reinforce"}
    for algo in summary:
        assert summary[algo]["success_rate_mean"] == pytest.approx(1.0)

    env = GridworldEnv()
    vi = ValueIterationAgent().load(ckpt_dir / "value_iteration.npz")
    assert evaluate_agent(vi, env, [10_000])["summary"]["success_rate"] == 1.0

    qa = QLearningAgent()
    qa.load(ckpt_dir / "q_learning_seed42.npz")
    assert evaluate_agent(qa, env, [10_000])["summary"]["success_rate"] == 1.0

    ra = REINFORCEAgent()
    ra.load(ckpt_dir / "reinforce_seed42.pt")
    assert evaluate_agent(ra, env, [10_000])["summary"]["success_rate"] == 1.0

    curves = json.loads((RESULTS / "training_curves.json").read_text(encoding="utf-8"))
    assert len(curves["q_learning"]["episode_rewards"]) == 5
    assert len(curves["reinforce"]["episode_rewards"]) == 5


def test_unfamiliar_variants_preserve_valid_mdp_and_replanning() -> None:
    for vkey in VARIANTS:
        env = make_env(vkey)
        env.verify_transition_model()
        s, _ = env.reset(seed=123)
        assert 0 <= s < 144

    # Slippery model has stochastic branches summing to 1
    slip_env = VariantGridworldEnv(slip_prob=0.20)
    multi_branch = any(len(slip_env.P[0][a]) > 1 for a in range(4))
    assert multi_branch

    # Random start visits multiple distinct start cells across seeds
    rs_env = make_env("random_start")
    starts = {GridworldEnv.decode_state(rs_env.reset(seed=i)[0])[:2] for i in range(40)}
    assert len(starts) > 5
    assert GOAL_POS not in starts

    # Blocked corridor breaks frozen VI from (0,0) unless VI re-plans on the variant's P
    blocked = make_env("blocked_corridor")
    vi_replanned = ValueIterationAgent(env=blocked, gamma=0.99, theta=1e-6)
    vi_replanned.solve()
    assert evaluate_agent(vi_replanned, make_env("blocked_corridor"), [10_000])["summary"]["success_rate"] == 1.0

    # Invalid extra obstacles on start/goal or disconnecting map must raise ValueError
    with pytest.raises(ValueError):
        VariantGridworldEnv(extra_obstacles=[START_POS])
    with pytest.raises(ValueError):
        VariantGridworldEnv(extra_obstacles=[(0, 1), (1, 0)])


def test_pygame_gui_headless_all_tabs_and_actions() -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from src.gui.app import GridworldStudioApp

    app = GridworldStudioApp(headless=True)
    try:
        # Tab 1: Arena rollout, variant switch, obstacle edit, batch eval
        app.render()
        app.handle_action("ctrl:q_learning")
        app.step_arena()
        assert app.steps == 1
        app.handle_action("arena_eval20")
        assert app.batch_eval_summary is not None
        assert app.batch_eval_summary["success_rate"] == 1.0

        app.handle_action("toggle_edit_obs")
        app._toggle_custom_obstacle((2, 2))
        assert (2, 2) in app.custom_obstacles
        app.handle_action("clear_custom_obs")
        assert not app.custom_obstacles

        # Tab 2: Live Training Lab (Value Iteration instant + short Q-learning slice)
        app.handle_action("tab:train")
        app.handle_action("talgo:value_iteration")
        app.handle_action("train_start_stop")
        assert app.live_eval_result is not None
        app.render()

        app.handle_action("talgo:q_learning")
        app.ep_idx = 0  # 300 episodes
        app.handle_action("train_start_stop")
        while app.is_training:
            app.update(0.016)
        assert app.train_ep_cursor == 300
        app.handle_action("train_deploy")
        assert app.active_tab == "arena"

        # Tab 3: Benchmark & Figures Gallery
        app.handle_action("tab:results")
        for sub in ("figures", "canonical", "bonus"):
            app.handle_action(f"rsub:{sub}")
            app.render()
    finally:
        app.close()


def test_pygame_gui_exhaustive_reinforce_and_all_controls(tmp_path: Path) -> None:
    """Stress-test every controller (especially REINFORCE), variant, stepper, training mode, and mouse click."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import shutil
    import pygame
    from src.gui.app import FIGURE_CATALOG, GridworldStudioApp

    # Copy existing results into tmp_path so checkpoint saving never mutates repo artifacts
    tmp_results = tmp_path / "results"
    shutil.copytree(RESULTS, tmp_results)

    app = GridworldStudioApp(results_dir=tmp_results, headless=True)
    try:
        # 1. Exercise ALL 4 controllers across ALL 5 variants, checkpoint cycling & overlays
        for ctrl in ("human", "value_iteration", "q_learning", "reinforce"):
            app.handle_action(f"ctrl:{ctrl}")
            app.render()

            if ctrl == "value_iteration":
                app.handle_action("vi_replan_toggle")
                app.render()
                app.handle_action("vi_replan_toggle")
                app.render()
            elif ctrl == "q_learning":
                for _ in range(6):
                    app.handle_action("q_next")
                    app.render()
                app.handle_action("q_prev")
                app.render()
            elif ctrl == "reinforce":
                for _ in range(6):
                    app.handle_action("rf_next")
                    app.render()
                app.handle_action("rf_prev")
                app.render()

            for vkey in VARIANTS:
                app.handle_action(f"var:{vkey}")
                app.render()
                if ctrl == "human":
                    for k in (pygame.K_DOWN, pygame.K_RIGHT, pygame.K_UP, pygame.K_LEFT, pygame.K_w, pygame.K_s, pygame.K_a, pygame.K_d):
                        app._handle_key(k)
                    app.render()
                else:
                    # Auto-play rollout + batch eval
                    app.handle_action("speed:4")
                    app.handle_action("play_pause")
                    for _ in range(20):
                        app.update(0.15)
                        app.render()
                        if not app.playing:
                            break
                    app.handle_action("arena_eval20")
                    assert app.batch_eval_summary is not None
                    app.render()

            # Toggle overlays & seed controls
            for toggle in ("toggle_arrows", "toggle_heatmap", "toggle_trail", "seed_inc", "seed_dec", "seed_rand", "reset_ep"):
                app.handle_action(toggle)
                app.render()
            for toggle in ("toggle_arrows", "toggle_heatmap", "toggle_trail"):
                app.handle_action(toggle)

        # 2. Obstacle editor edge cases (protected cells, disconnecting walls, valid wall)
        app.handle_action("var:canonical")
        app.handle_action("ctrl:reinforce")
        app.handle_action("toggle_edit_obs")
        app._toggle_custom_obstacle(START_POS)
        app._toggle_custom_obstacle(GOAL_POS)
        app._toggle_custom_obstacle((1, 1))  # fixed obstacle
        app._toggle_custom_obstacle((0, 1))
        app._toggle_custom_obstacle((1, 0))  # would disconnect start -> must be rejected cleanly
        assert (1, 0) not in app.custom_obstacles
        app.render()
        app.handle_action("clear_custom_obs")

        # 3. Tab 2: Live Training Lab for ALL 3 algorithms (including REINFORCE!) + Save + Deploy
        app.handle_action("tab:train")
        for talgo in ("value_iteration", "q_learning", "reinforce"):
            app.handle_action(f"talgo:{talgo}")
            for stepper in ("ep_dec", "ep_inc", "lr_dec", "lr_inc", "gamma_dec", "gamma_inc", "aux_dec", "aux_inc", "tseed_dec", "tseed_inc"):
                app.handle_action(stepper)
            app.ep_idx = 0  # 300 episodes for fast test
            app.render()

            # Start training, render mid-training, then let it finish
            app.handle_action("train_start_stop")
            app.update(0.016)
            app.render()
            while app.is_training:
                app.update(0.016)
            app.render()
            assert app.live_eval_result is not None

            # Save checkpoint to tmp_results & deploy to Arena, then render & step in Arena!
            app.handle_action("train_save")
            app.handle_action("train_deploy")
            assert app.active_tab == "arena"
            app.render()
            app.step_arena()
            app.render()
            app.handle_action("tab:train")

        # Also test stopping REINFORCE mid-training
        app.handle_action("talgo:reinforce")
        app.ep_idx = 0
        app.handle_action("train_start_stop")
        app.update(0.016)
        assert app.is_training
        app.handle_action("train_start_stop")  # stop early
        assert not app.is_training
        app.render()

        # 4. Tab 3: All 9 figures + tables + Reload + real MOUSEBUTTONDOWN event dispatch
        app.handle_action("tab:results")
        app.handle_action("rsub:figures")
        for idx in range(len(FIGURE_CATALOG)):
            app.handle_action(f"fig:{idx}")
            app.render()
        app.handle_action("reload_results")
        app.render()

        # Post an actual mouse click on the Arena tab button via Pygame event queue
        arena_btn = next(b for b in app.buttons if b.key == "tab:arena")
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": arena_btn.rect.center}))
        app.process_events()
        assert app.active_tab == "arena"
    finally:
        app.close()


def test_pygame_gui_3d_mode_models_camera_picking_and_particles() -> None:
    """Verify 3D perspective view, camera orbit/zoom/presets, 3D ray picking, and particles."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from src.gui.app import GridworldStudioApp
    from src.gui.renderer3d import _cell_center_xz

    app = GridworldStudioApp(headless=True)
    try:
        # Starts in 3D mode and toggles cleanly to 2D and back via action and V key
        assert app.view_mode == "3d"
        app.render()
        app._handle_key(pygame.K_v)
        assert app.view_mode == "2d"
        app.render()
        app.handle_action("view:3d")
        assert app.view_mode == "3d"
        app.render()

        # Exercise all camera presets, auto-orbit, keyboard orbit/zoom, mouse drag, and wheel
        for cam_act in ("cam:iso", "cam:low", "cam:top3d", "cam:hero", "cam:orbit", "cam:orbit", "cam:rot_l", "cam:rot_r", "cam:zoom_in", "cam:zoom_out"):
            app.handle_action(cam_act)
            app.update(0.05)
            app.render()
        for k in (pygame.K_q, pygame.K_e, pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
            app._handle_key(k)
            app.update(0.03)
        app.handle_action("cam:hero")
        for _ in range(30):
            app.update(0.05)
        app.render()

        # Exact 3D ray-to-ground picking: project center of (2, 2) and click to toggle custom wall
        wx, wz = _cell_center_xz(2.0, 2.0)
        proj = app.renderer_3d.camera.project_point((wx, 0.0, wz))
        assert proj is not None
        picked = app.renderer_3d.camera.pick_cell(proj[0], proj[1])
        assert picked == (2, 2)

        app.handle_action("toggle_edit_obs")
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (proj[0], proj[1])}))
        app.process_events()
        assert (2, 2) in app.custom_obstacles
        app.render()
        # Click again to remove
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": (proj[0], proj[1])}))
        app.process_events()
        assert (2, 2) not in app.custom_obstacles
        app.handle_action("toggle_edit_obs")

        # Mouse drag orbit when Edit Walls is OFF + wheel zoom
        vp_center = app.viewport_3d.center
        yaw_before = app.renderer_3d.camera._target_yaw
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, {"button": 1, "pos": vp_center}))
        pygame.event.post(pygame.event.Event(pygame.MOUSEMOTION, {"pos": (vp_center[0] + 40, vp_center[1] - 10)}))
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONUP, {"button": 1, "pos": (vp_center[0] + 40, vp_center[1] - 10)}))
        pygame.event.post(pygame.event.Event(pygame.MOUSEWHEEL, {"x": 0, "y": 1}))
        app.process_events()
        assert app.renderer_3d.camera._target_yaw != yaw_before
        app.update(0.05)
        app.render()

        # Full VI episode in 3D: spawns collectible + goal particle bursts and reaches goal cleanly
        app.handle_action("ctrl:value_iteration")
        app.handle_action("var:original_baseline")
        app.reset_arena_episode()
        saw_particles = False
        for _ in range(15):
            app.step_arena()
            if app.renderer_3d.particles:
                saw_particles = True
            app.update(0.03)
            app.render()
            if app.terminated:
                break
        assert app.terminated
        assert saw_particles

        # Exercise Human, Q-Learning, REINFORCE on Bonus Variants in 3D
        for ctrl, vkey in (
            ("human", "variant_start_dist"),
            ("q_learning", "variant_transition_slip"),
            ("reinforce", "variant_reward_shift"),
        ):
            app.handle_action(f"ctrl:{ctrl}")
            app.handle_action(f"var:{vkey}")
            if ctrl == "human":
                app._handle_key(pygame.K_DOWN)
                app._handle_key(pygame.K_RIGHT)
            else:
                for _ in range(5):
                    app.step_arena()
            app.update(0.05)
            app.render()
    finally:
        app.close()
