"""Software 3D perspective renderer and procedural 3D models for GridIsExist Studio.

Renders the full 6x6 Gridworld arena in true 3D perspective using pure Pygame +
NumPy (zero external OpenGL/3D dependencies, fully compatible with headless
SDL tests and live 60-FPS interactive play).

Supported features (100% parity with 2D Arena):
- Smooth orbital perspective camera (yaw, pitch, zoom, camera presets, auto-orbit)
- Exact inverse ray-to-ground picking so hover inspection and wall editing work in 3D
- Beveled floating 3D arena platform with glowing rim and edge coordinates
- 3D Value Heatmap tiles, 3D Policy Arrows, and elevated glowing 3D path trail
- Procedural 3D Models with directional + rim lighting and ground shadows:
  * Autonomous Robot Agent (hover ring, armored torso, visor head, thrusters,
    pulsing antenna, directional facing, hop arc, collision shake, slip spin)
  * Two-tier Sci-Fi Monolith Obstacle Pillars (canonical & custom sandbox walls)
  * Spinning floating Octahedron Collectible Crystals (C0, C1) with floor sockets
  * Glowing Emerald Goal Portal Monument with twin pylons, spinning core & light beam
  * 3D particle bursts for collectible pickup, collisions, slips, and goal arrival
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pygame

from src.env.gridworld import (
    ACTION_DELTAS,
    COLLECTIBLES,
    DOWN,
    GOAL_POS,
    GRID_COLS,
    GRID_ROWS,
    LEFT,
    OBSTACLES,
    RIGHT,
    START_POS,
    UP,
    GridworldEnv,
)
from src.gui.theme import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_PRIMARY,
    ACCENT_ROSE,
    ACCENT_TEAL,
    BG_CANVAS,
    BG_CARD,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TILE_BASE,
    TILE_CUSTOM_OBS,
    TILE_GOAL,
    TILE_OBSTACLE,
    TILE_START,
    draw_pill,
    draw_text,
    heatmap_color,
    lerp_color,
)

Vec3 = Tuple[float, float, float]
Color = Tuple[int, int, int]

# Normalized lighting directions in world space (+Y up, +X right, +Z south/down)
_KEY_LIGHT = np.array([-0.48, 0.80, 0.36], dtype=np.float64)
_KEY_LIGHT /= np.linalg.norm(_KEY_LIGHT)
_FILL_LIGHT = np.array([0.62, 0.32, -0.71], dtype=np.float64)
_FILL_LIGHT /= np.linalg.norm(_FILL_LIGHT)
_KLX, _KLY, _KLZ = float(_KEY_LIGHT[0]), float(_KEY_LIGHT[1]), float(_KEY_LIGHT[2])
_FLX, _FLY, _FLZ = float(_FILL_LIGHT[0]), float(_FILL_LIGHT[1]), float(_FILL_LIGHT[2])

# Camera presets: (yaw_deg, pitch_deg, distance) — calibrated so all 4 board corners
# (S, C0, C1, GOAL) fit comfortably inside the Arena viewport with clean margins.
CAMERA_PRESETS: Dict[str, Tuple[float, float, float]] = {
    "hero": (-26.0, 40.0, 11.4),
    "iso": (-42.0, 38.0, 11.3),
    "low": (-22.0, 26.0, 11.2),
    "top3d": (-6.0, 62.0, 10.7),
}

# Action -> robot facing angle (radians in XZ plane where 0 = +X RIGHT, +pi/2 = +Z DOWN)
_ACTION_YAW: Dict[int, float] = {
    RIGHT: 0.0,
    DOWN: math.pi * 0.5,
    LEFT: math.pi,
    UP: -math.pi * 0.5,
}


def _clamp_color(r: float, g: float, b: float) -> Color:
    return (
        max(0, min(255, int(r))),
        max(0, min(255, int(g))),
        max(0, min(255, int(b))),
    )


def _shade_color_scalar(
    base: Color,
    nx: float,
    ny: float,
    nz: float,
    vx: float,
    vy: float,
    vz: float,
    ambient: float = 0.34,
    spec_strength: float = 0.0,
    spec_power: float = 18.0,
    emissive: float = 0.0,
) -> Color:
    """Fast scalar directional + rim + Blinn-Phong specular lighting."""
    if emissive >= 1.0:
        return base
    ndotl = nx * _KLX + ny * _KLY + nz * _KLZ
    if ndotl < 0.0:
        ndotl = 0.0
    rim = nx * _FLX + ny * _FLY + nz * _FLZ
    rim = rim * 0.24 if rim > 0.0 else 0.0
    intensity = ambient + (1.0 - ambient) * (0.88 * ndotl + rim)
    if emissive > intensity:
        intensity = emissive

    spec = 0.0
    if spec_strength > 0.0 and ndotl > 0.0:
        hx = _KLX + vx
        hy = _KLY + vy
        hz = _KLZ + vz
        hn = math.sqrt(hx * hx + hy * hy + hz * hz)
        if hn > 1e-8:
            ndoth = (nx * hx + ny * hy + nz * hz) / hn
            if ndoth > 0.0:
                spec = (ndoth ** spec_power) * spec_strength

    r = base[0] * intensity + 255.0 * spec
    g = base[1] * intensity + 255.0 * spec
    b = base[2] * intensity + 255.0 * spec
    if intensity < 0.55:
        b += (0.55 - intensity) * 14.0
    return _clamp_color(r, g, b)


def _cell_center_xz(row: float, col: float) -> Tuple[float, float]:
    """Map continuous grid coordinates (row, col) to world (x, z)."""
    return (col - (GRID_COLS - 1) * 0.5, row - (GRID_ROWS - 1) * 0.5)


def _rotate_y_points(pts: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate Nx3 points around the +Y axis by ``yaw`` (0 = +X, +pi/2 = +Z)."""
    c = math.cos(yaw)
    s = math.sin(yaw)
    out = pts.copy()
    x = pts[:, 0]
    z = pts[:, 2]
    out[:, 0] = x * c - z * s
    out[:, 2] = x * s + z * c
    return out


@dataclass
class _Particle3D:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    color: Color
    life: float
    max_life: float
    size: float


@dataclass
class _Face3D:
    """A single projected polygon ready for depth-sorted Painter's rendering."""

    depth: float
    pts_2d: List[Tuple[int, int]]
    color: Color
    edge_color: Optional[Color] = None
    edge_width: int = 1
    alpha: int = 255


class Camera3D:
    """Orbital perspective camera looking at the center of the 6x6 Gridworld."""

    def __init__(self) -> None:
        self.yaw_deg: float = -26.0
        self.pitch_deg: float = 40.0
        self.distance: float = 11.4
        self.target: np.ndarray = np.array([0.0, 0.06, 0.0], dtype=np.float64)
        self.fov_deg: float = 42.0
        self.auto_orbit: bool = False
        self.preset_name: str = "hero"

        # Smooth interpolation targets
        self._target_yaw: float = self.yaw_deg
        self._target_pitch: float = self.pitch_deg
        self._target_dist: float = self.distance

        # Cached camera basis updated every frame
        self.eye: np.ndarray = np.zeros(3, dtype=np.float64)
        self.forward: np.ndarray = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.right: np.ndarray = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.up: np.ndarray = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self._last_viewport: pygame.Rect = pygame.Rect(0, 0, 640, 480)
        self._focal: float = 600.0
        self._update_basis()

    def set_preset(self, name: str) -> None:
        if name not in CAMERA_PRESETS:
            return
        y, p, d = CAMERA_PRESETS[name]
        self._target_yaw = y
        self._target_pitch = p
        self._target_dist = d
        self.preset_name = name
        self.auto_orbit = False

    def orbit_by(self, dyaw_deg: float, dpitch_deg: float = 0.0) -> None:
        self.auto_orbit = False
        self.preset_name = "custom"
        self._target_yaw = (self._target_yaw + dyaw_deg + 180.0) % 360.0 - 180.0
        self._target_pitch = max(16.0, min(74.0, self._target_pitch + dpitch_deg))

    def zoom_by(self, delta: float) -> None:
        self._target_dist = max(7.2, min(16.5, self._target_dist + delta))

    def update(self, dt: float) -> None:
        if self.auto_orbit:
            self._target_yaw = (self._target_yaw + dt * 22.0 + 180.0) % 360.0 - 180.0

        # Shortest-angle smooth interpolation for yaw
        diff = ((self._target_yaw - self.yaw_deg + 180.0) % 360.0) - 180.0
        rate = min(1.0, dt * 11.0)
        self.yaw_deg = ((self.yaw_deg + diff * rate + 180.0) % 360.0) - 180.0
        self.pitch_deg += (self._target_pitch - self.pitch_deg) * rate
        self.distance += (self._target_dist - self.distance) * rate
        self._update_basis()

    def _update_basis(self) -> None:
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        cp = math.cos(pitch)
        sp = math.sin(pitch)
        sy = math.sin(yaw)
        cy = math.cos(yaw)

        # Eye sits around +Z at yaw=0 looking toward -Z so r=0 is back/top and c=0 is left
        self.eye = self.target + np.array(
            [self.distance * cp * sy, self.distance * sp, self.distance * cp * cy],
            dtype=np.float64,
        )
        fwd = self.target - self.eye
        self.forward = fwd / max(1e-9, float(np.linalg.norm(fwd)))
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        r_vec = np.cross(self.forward, world_up)
        self.right = r_vec / max(1e-9, float(np.linalg.norm(r_vec)))
        self.up = np.cross(self.right, self.forward)

    def bind_viewport(self, rect: pygame.Rect) -> None:
        self._last_viewport = rect
        dim = min(rect.width * 0.90, rect.height * 1.04)
        self._focal = (dim * 0.5) / math.tan(math.radians(self.fov_deg * 0.5))

    def project_points(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project Nx3 world points -> (sx, sy, depth) arrays."""
        rel = pts - self.eye
        cx = rel @ self.right
        cy = rel @ self.up
        cz = rel @ self.forward
        safe_z = np.maximum(cz, 0.15)
        vp = self._last_viewport
        sx = vp.centerx + (cx / safe_z) * self._focal
        sy = vp.centery - (cy / safe_z) * self._focal
        return sx, sy, cz

    def project_point(self, pt: Vec3) -> Optional[Tuple[int, int, float]]:
        rel = np.array(pt, dtype=np.float64) - self.eye
        cz = float(np.dot(rel, self.forward))
        if cz <= 0.15:
            return None
        cx = float(np.dot(rel, self.right))
        cy = float(np.dot(rel, self.up))
        vp = self._last_viewport
        sx = int(vp.centerx + (cx / cz) * self._focal)
        sy = int(vp.centery - (cy / cz) * self._focal)
        return (sx, sy, cz)

    def pick_cell(self, mx: int, my: int) -> Optional[Tuple[int, int]]:
        """Intersect screen ray (mx, my) with ground plane y=0 and return (row, col)."""
        vp = self._last_viewport
        if not vp.collidepoint(mx, my) or self._focal <= 1.0:
            return None
        ndc_x = (mx - vp.centerx) / self._focal
        ndc_y = -(my - vp.centery) / self._focal
        ray = self.forward + ndc_x * self.right + ndc_y * self.up
        ray_norm = float(np.linalg.norm(ray))
        if ray_norm < 1e-9:
            return None
        ray /= ray_norm
        if abs(ray[1]) < 1e-6:
            return None
        t = -float(self.eye[1]) / float(ray[1])
        if t <= 0.0:
            return None
        hit_x = float(self.eye[0] + t * ray[0])
        hit_z = float(self.eye[2] + t * ray[2])
        col = int(math.floor(hit_x + GRID_COLS * 0.5))
        row = int(math.floor(hit_z + GRID_ROWS * 0.5))
        if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
            return (row, col)
        return None


# ------------------------------------------------------------------ Mesh builders
def _box_mesh(
    cx: float,
    cy_bot: float,
    cz: float,
    wx: float,
    h: float,
    wz: float,
    top_scale: float = 1.0,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """Return vertices (8x3) and outward-wound quad faces for a frustum/box."""
    hx, hz = wx * 0.5, wz * 0.5
    tx, tz = hx * top_scale, hz * top_scale
    y0, y1 = cy_bot, cy_bot + h
    verts = np.array(
        [
            [cx - hx, y0, cz - hz],  # 0 back-left bottom
            [cx + hx, y0, cz - hz],  # 1 back-right bottom
            [cx + hx, y0, cz + hz],  # 2 front-right bottom
            [cx - hx, y0, cz + hz],  # 3 front-left bottom
            [cx - tx, y1, cz - tz],  # 4 back-left top
            [cx + tx, y1, cz - tz],  # 5 back-right top
            [cx + tx, y1, cz + tz],  # 6 front-right top
            [cx - tx, y1, cz + tz],  # 7 front-left top
        ],
        dtype=np.float64,
    )
    # Outward normals verified via right-hand rule: cross(v1-v0, v2-v0) points outward
    faces = [
        (4, 7, 6, 5),  # top (+Y)
        (0, 1, 2, 3),  # bottom (-Y)
        (3, 2, 6, 7),  # front (+Z)
        (1, 0, 4, 5),  # back (-Z)
        (2, 1, 5, 6),  # right (+X)
        (0, 3, 7, 4),  # left (-X)
    ]
    return verts, faces


def _prism_mesh(
    cx: float,
    y0: float,
    cz: float,
    r_bot: float,
    r_top: float,
    h: float,
    sides: int = 8,
    phase: float = math.pi / 8.0,
) -> Tuple[np.ndarray, List[Tuple[int, ...]]]:
    """Return vertices and outward-wound faces for an N-sided beveled prism."""
    y1 = y0 + h
    verts = []
    for i in range(sides):
        ang = phase + (2.0 * math.pi * i) / sides
        verts.append([cx + r_bot * math.cos(ang), y0, cz + r_bot * math.sin(ang)])
    for i in range(sides):
        ang = phase + (2.0 * math.pi * i) / sides
        verts.append([cx + r_top * math.cos(ang), y1, cz + r_top * math.sin(ang)])
    v_arr = np.array(verts, dtype=np.float64)

    faces: List[Tuple[int, ...]] = []
    # Top cap (+Y outward: reverse angle order since +X to +Z is clockwise around +Y)
    faces.append(tuple(sides + i for i in range(sides - 1, -1, -1)))
    # Side quads
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((i, j, sides + j, sides + i))
    return v_arr, faces


def _octahedron_mesh(
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    height_half: float,
    yaw: float,
) -> Tuple[np.ndarray, List[Tuple[int, int, int]]]:
    """Spinning 8-faced crystal mesh centered at (cx, cy, cz)."""
    local = np.array(
        [
            [0.0, height_half, 0.0],   # 0 top apex
            [0.0, -height_half, 0.0],  # 1 bottom apex
            [radius, 0.0, 0.0],        # 2 +X
            [0.0, 0.0, radius],        # 3 +Z
            [-radius, 0.0, 0.0],       # 4 -X
            [0.0, 0.0, -radius],       # 5 -Z
        ],
        dtype=np.float64,
    )
    rot = _rotate_y_points(local, yaw)
    rot[:, 0] += cx
    rot[:, 1] += cy
    rot[:, 2] += cz
    # Outward-wound triangles
    faces = [
        (0, 3, 2),
        (0, 4, 3),
        (0, 5, 4),
        (0, 2, 5),
        (1, 2, 3),
        (1, 3, 4),
        (1, 4, 5),
        (1, 5, 2),
    ]
    return rot, faces


class Gridworld3DRenderer:
    """High-craft 3D Arena renderer plugged directly into GridworldStudioApp."""

    def __init__(self) -> None:
        self.camera = Camera3D()
        self.time: float = 0.0
        self.robot_yaw: float = _ACTION_YAW[DOWN]
        self.target_robot_yaw: float = _ACTION_YAW[DOWN]
        self.hop_phase: float = 0.0  # 1 -> 0 jump animation when moving tiles
        self.slip_spin: float = 0.0  # extra celebratory/slip spin radians
        self.particles: List[_Particle3D] = []
        self.hovered_cell: Optional[Tuple[int, int]] = None

        # Pre-baked subtle backdrop star coordinates (deterministic)
        rng = random.Random(322)
        self._stars: List[Tuple[float, float, int, int]] = [
            (rng.random(), rng.random() * 0.62, rng.randint(1, 2), rng.randint(55, 130))
            for _ in range(44)
        ]
        # Cached vertical gradient surface and reusable alpha overlay per viewport size
        self._bg_cache: Dict[Tuple[int, int], pygame.Surface] = {}
        self._alpha_surf: Optional[pygame.Surface] = None
        self._alpha_size: Tuple[int, int] = (0, 0)

    # ------------------------------------------------------------------ triggers & animations
    def reset_effects(self) -> None:
        self.particles.clear()
        self.hop_phase = 0.0
        self.slip_spin = 0.0
        self.robot_yaw = _ACTION_YAW[DOWN]
        self.target_robot_yaw = _ACTION_YAW[DOWN]

    def on_agent_step(
        self,
        action: int,
        new_row: int,
        new_col: int,
        moved: bool,
        collision: bool,
        slipped: bool,
        collected_now: bool,
        goal_reached: bool,
    ) -> None:
        if action in _ACTION_YAW:
            self.target_robot_yaw = _ACTION_YAW[action]
        if moved:
            self.hop_phase = 1.0
        wx, wz = _cell_center_xz(float(new_row), float(new_col))
        if collision:
            self._spawn_burst(wx, 0.42, wz, ACCENT_ROSE, count=14, speed=1.6)
        if slipped:
            self.slip_spin = math.pi * 2.0
            self._spawn_burst(wx, 0.35, wz, ACCENT_AMBER, count=12, speed=1.4)
        if collected_now:
            self._spawn_burst(wx, 0.45, wz, (253, 224, 71), count=22, speed=2.2)
        if goal_reached:
            self._spawn_burst(wx, 0.55, wz, ACCENT_EMERALD, count=36, speed=2.6)

    def _spawn_burst(
        self, x: float, y: float, z: float, color: Color, count: int = 16, speed: float = 1.8
    ) -> None:
        for _ in range(count):
            ang = random.uniform(0.0, 2.0 * math.pi)
            spd = random.uniform(0.35, 1.0) * speed
            vy = random.uniform(0.8, 2.2) * (speed * 0.65)
            tint = lerp_color(color, (255, 255, 255), random.uniform(0.0, 0.42))
            life = random.uniform(0.45, 0.95)
            self.particles.append(
                _Particle3D(
                    x=x + random.uniform(-0.12, 0.12),
                    y=y + random.uniform(-0.05, 0.12),
                    z=z + random.uniform(-0.12, 0.12),
                    vx=math.cos(ang) * spd,
                    vy=vy,
                    vz=math.sin(ang) * spd,
                    color=tint,
                    life=life,
                    max_life=life,
                    size=random.uniform(2.5, 5.2),
                )
            )

    def update(self, dt: float) -> None:
        self.time += dt
        self.camera.update(dt)

        # Smooth robot facing interpolation
        diff = ((self.target_robot_yaw - self.robot_yaw + math.pi) % (2.0 * math.pi)) - math.pi
        self.robot_yaw += diff * min(1.0, dt * 14.0)

        if self.hop_phase > 0.0:
            self.hop_phase = max(0.0, self.hop_phase - dt * 5.2)
        if self.slip_spin > 0.0:
            self.slip_spin = max(0.0, self.slip_spin - dt * 10.0)

        # Update 3D particles with gravity
        alive: List[_Particle3D] = []
        for p in self.particles:
            p.life -= dt
            if p.life <= 0.0:
                continue
            p.vy -= 4.2 * dt
            p.x += p.vx * dt
            p.y = max(0.02, p.y + p.vy * dt)
            p.z += p.vz * dt
            alive.append(p)
        self.particles = alive

    # ------------------------------------------------------------------ low-level mesh submission
    def _emit_mesh(
        self,
        faces_out: List[_Face3D],
        verts: np.ndarray,
        face_indices: Sequence[Sequence[int]],
        base_color: Color,
        edge_color: Optional[Color] = None,
        edge_width: int = 1,
        ambient: float = 0.34,
        spec_strength: float = 0.0,
        emissive: float = 0.0,
        cull_backfaces: bool = True,
        face_colors: Optional[Dict[int, Color]] = None,
        depth_bias: float = 0.0,
    ) -> None:
        sx, sy, cz = self.camera.project_points(verts)
        sx_l = sx.tolist()
        sy_l = sy.tolist()
        cz_l = cz.tolist()
        v_l = verts.tolist()
        ex, ey, ez = float(self.camera.eye[0]), float(self.camera.eye[1]), float(self.camera.eye[2])

        for f_idx, idxs in enumerate(face_indices):
            n_idx = len(idxs)
            min_z = 1e9
            sum_z = 0.0
            cx = cy = cz_c = 0.0
            for i in idxs:
                zi = cz_l[i]
                if zi < min_z:
                    min_z = zi
                sum_z += zi
                vi = v_l[i]
                cx += vi[0]
                cy += vi[1]
                cz_c += vi[2]
            if min_z <= 0.25:
                continue

            p0 = v_l[idxs[0]]
            p1 = v_l[idxs[1]]
            p2 = v_l[idxs[2]]
            ax, ay, az = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
            bx, by, bz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
            nx = ay * bz - az * by
            ny = az * bx - ax * bz
            nz = ax * by - ay * bx
            n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
            if n_len < 1e-9:
                continue
            inv_n = 1.0 / n_len
            nx *= inv_n
            ny *= inv_n
            nz *= inv_n

            inv_k = 1.0 / n_idx
            vx = ex - cx * inv_k
            vy = ey - cy * inv_k
            vz = ez - cz_c * inv_k
            v_len = math.sqrt(vx * vx + vy * vy + vz * vz)
            if v_len > 1e-9:
                inv_v = 1.0 / v_len
                vx *= inv_v
                vy *= inv_v
                vz *= inv_v

            facing = nx * vx + ny * vy + nz * vz
            if cull_backfaces and facing <= -0.02:
                continue
            if not cull_backfaces and facing < 0.0:
                nx, ny, nz = -nx, -ny, -nz

            col_base = face_colors.get(f_idx, base_color) if face_colors else base_color
            shaded = _shade_color_scalar(
                col_base,
                nx,
                ny,
                nz,
                vx,
                vy,
                vz,
                ambient=ambient,
                spec_strength=spec_strength,
                emissive=emissive,
            )
            pts2d = [(int(sx_l[i]), int(sy_l[i])) for i in idxs]
            depth = (sum_z * inv_k) + depth_bias
            faces_out.append(_Face3D(depth=depth, pts_2d=pts2d, color=shaded, edge_color=edge_color, edge_width=edge_width))

    def _draw_backdrop(self, surface: pygame.Surface, vp: pygame.Rect) -> None:
        key = (vp.width, vp.height)
        if key not in self._bg_cache:
            bg = pygame.Surface((vp.width, vp.height))
            top_col = (8, 13, 27)
            mid_col = (14, 23, 44)
            bot_col = (9, 14, 26)
            h = max(1, vp.height)
            for y in range(h):
                t = y / float(h)
                if t < 0.55:
                    col = lerp_color(top_col, mid_col, t / 0.55)
                else:
                    col = lerp_color(mid_col, bot_col, (t - 0.55) / 0.45)
                pygame.draw.line(bg, col, (0, y), (vp.width, y))
            for fx, fy, rad, bri in self._stars:
                pygame.draw.circle(bg, (bri, bri + 18, min(255, bri + 55)), (int(fx * vp.width), int(fy * vp.height)), rad)
            self._bg_cache[key] = bg
        surface.blit(self._bg_cache[key], vp.topleft)

    def _draw_shadow_disc(
        self,
        overlay: pygame.Surface,
        vp_offset: Tuple[int, int],
        wx: float,
        wz: float,
        radius: float,
        alpha: int = 115,
        color: Color = (4, 8, 18),
    ) -> None:
        sides = 10
        pts = np.array(
            [
                [wx + radius * math.cos(2.0 * math.pi * i / sides), 0.011, wz + radius * math.sin(2.0 * math.pi * i / sides)]
                for i in range(sides)
            ],
            dtype=np.float64,
        )
        sx, sy, cz = self.camera.project_points(pts)
        if float(np.min(cz)) <= 0.25:
            return
        poly = [(int(sx[i]) - vp_offset[0], int(sy[i]) - vp_offset[1]) for i in range(sides)]
        pygame.draw.polygon(overlay, (*color, alpha), poly)

    # ------------------------------------------------------------------ 3D Entity Builders
    def _build_board_plinth(self, faces: List[_Face3D]) -> None:
        """Thick beveled floating platform supporting the 6x6 arena."""
        # Lower pedestal
        v_low, f_low = _box_mesh(0.0, -0.34, 0.0, 6.32, 0.22, 6.32, top_scale=1.02)
        self._emit_mesh(
            faces,
            v_low,
            f_low,
            base_color=(20, 29, 49),
            edge_color=(36, 52, 82),
            ambient=0.35,
            depth_bias=0.35,
        )
        # Upper deck rim
        v_top, f_top = _box_mesh(0.0, -0.12, 0.0, 6.46, 0.12, 6.46, top_scale=0.985)
        self._emit_mesh(
            faces,
            v_top,
            f_top,
            base_color=(28, 41, 68),
            edge_color=(56, 189, 248),
            ambient=0.40,
            face_colors={0: (17, 25, 44)},
            depth_bias=0.25,
        )

    def _build_obstacle_pillar(
        self,
        faces: List[_Face3D],
        row: int,
        col: int,
        is_custom: bool,
    ) -> None:
        """Two-tier beveled Sci-Fi Monolith obstacle pillar."""
        wx, wz = _cell_center_xz(float(row), float(col))
        if is_custom:
            body_col = (124, 58, 178)
            cap_col = (168, 85, 247)
            edge_col = (250, 204, 21)
            top_accent = (216, 180, 254)
        else:
            body_col = (52, 65, 92)
            cap_col = (74, 92, 126)
            edge_col = (100, 120, 158)
            top_accent = (94, 118, 160)

        # Tier 1: heavy armored base block
        v1, f1 = _box_mesh(wx, 0.01, wz, 0.84, 0.50, 0.84, top_scale=0.92)
        self._emit_mesh(
            faces,
            v1,
            f1,
            base_color=body_col,
            edge_color=edge_col,
            ambient=0.32,
            spec_strength=0.14,
            face_colors={0: cap_col},
        )
        # Tier 2: chamfered cap crown
        v2, f2 = _box_mesh(wx, 0.51, wz, 0.76, 0.16, 0.76, top_scale=0.74)
        self._emit_mesh(
            faces,
            v2,
            f2,
            base_color=cap_col,
            edge_color=edge_col,
            ambient=0.38,
            spec_strength=0.26,
            face_colors={0: top_accent},
        )

    def _build_collectible_crystal(
        self,
        faces: List[_Face3D],
        row: int,
        col: int,
        cid: int,
        collected: bool,
        reward_value: float,
    ) -> None:
        """Floor energy socket + spinning floating 3D octahedron crystal."""
        wx, wz = _cell_center_xz(float(row), float(col))
        # Floor socket ring
        sock_col = (78, 84, 98) if collected else ((180, 130, 48) if reward_value > 0.0 else (120, 116, 108))
        v_s, f_s = _prism_mesh(wx, 0.01, wz, 0.30, 0.24, 0.055, sides=8)
        self._emit_mesh(
            faces,
            v_s,
            f_s,
            base_color=sock_col,
            edge_color=(253, 224, 71) if (not collected and reward_value > 0.0) else (100, 116, 139),
            ambient=0.45,
        )
        if collected:
            return

        bob = 0.42 + 0.075 * math.sin(self.time * 3.2 + cid * 1.7)
        spin = self.time * 1.9 + cid * 1.2
        crys_col = (245, 158, 11) if reward_value > 0.0 else (168, 162, 158)
        crys_edge = (254, 243, 199) if reward_value > 0.0 else (214, 211, 209)
        v_c, f_c = _octahedron_mesh(wx, bob, wz, radius=0.22, height_half=0.30, yaw=spin)
        self._emit_mesh(
            faces,
            v_c,
            f_c,
            base_color=crys_col,
            edge_color=crys_edge,
            ambient=0.46,
            spec_strength=0.65,
            emissive=0.45 if reward_value > 0.0 else 0.25,
        )

    def _build_goal_monument(self, faces: List[_Face3D], row: int, col: int) -> None:
        """Stepped emerald portal base + twin pylons + spinning emerald beacon core."""
        wx, wz = _cell_center_xz(float(row), float(col))
        # Stepped portal pad
        v_pad, f_pad = _prism_mesh(wx, 0.01, wz, 0.42, 0.34, 0.08, sides=8)
        self._emit_mesh(
            faces,
            v_pad,
            f_pad,
            base_color=(16, 185, 129),
            edge_color=(167, 243, 208),
            ambient=0.52,
            emissive=0.45,
        )
        # Four sleek corner energy pylons
        for dx, dz in ((-0.33, -0.33), (0.33, -0.33), (0.33, 0.33), (-0.33, 0.33)):
            vp, fp = _box_mesh(wx + dx, 0.08, wz + dz, 0.11, 0.44, 0.11, top_scale=0.68)
            self._emit_mesh(
                faces,
                vp,
                fp,
                base_color=(15, 118, 110),
                edge_color=(52, 211, 153),
                ambient=0.42,
                spec_strength=0.35,
            )
        # Floating rotating emerald diamond beacon
        bob = 0.56 + 0.07 * math.sin(self.time * 2.8)
        v_g, f_g = _octahedron_mesh(wx, bob, wz, radius=0.19, height_half=0.26, yaw=-self.time * 2.1)
        self._emit_mesh(
            faces,
            v_g,
            f_g,
            base_color=(52, 211, 153),
            edge_color=(236, 253, 245),
            ambient=0.60,
            spec_strength=0.75,
            emissive=0.70,
        )

    def _build_robot_agent(
        self,
        faces: List[_Face3D],
        anim_row: float,
        anim_col: float,
        accent: Color,
        collision_flash: float,
    ) -> None:
        """Multi-part procedural 3D Autonomous Robot Agent."""
        wx, wz = _cell_center_xz(anim_row, anim_col)
        # Collision shake jitter + smooth hop arc + subtle idle float
        if collision_flash > 0.0:
            shake = math.sin(self.time * 55.0) * 0.06 * collision_flash
            wx += shake
            wz -= shake * 0.6

        hop_y = math.sin(self.hop_phase * math.pi) * 0.22
        idle_y = 0.03 * math.sin(self.time * 4.2)
        base_y = 0.05 + hop_y + idle_y
        yaw = self.robot_yaw + self.slip_spin

        body_accent = lerp_color(accent, ACCENT_ROSE, collision_flash) if collision_flash > 0.0 else accent
        chassis_dark = (34, 46, 70)
        head_light = lerp_color(body_accent, (240, 248, 255), 0.38)
        visor_col = (224, 242, 254) if collision_flash < 0.2 else (254, 205, 211)

        def _place_local_box(
            lx: float,
            ly: float,
            lz: float,
            bx: float,
            bh: float,
            bz: float,
            col: Color,
            edge: Optional[Color] = None,
            top_scale: float = 1.0,
            spec: float = 0.35,
            emissive: float = 0.0,
            face_cols: Optional[Dict[int, Color]] = None,
        ) -> None:
            v_loc, f_loc = _box_mesh(lx, ly, lz, bx, bh, bz, top_scale=top_scale)
            v_rot = _rotate_y_points(v_loc, yaw)
            v_rot[:, 0] += wx
            v_rot[:, 1] += base_y
            v_rot[:, 2] += wz
            self._emit_mesh(
                faces,
                v_rot,
                f_loc,
                base_color=col,
                edge_color=edge,
                ambient=0.38,
                spec_strength=spec,
                emissive=emissive,
                face_colors=face_cols,
            )

        # 1. Hover propulsion base ring (8-sided)
        v_ring, f_ring = _prism_mesh(wx, base_y, wz, 0.30, 0.25, 0.09, sides=8, phase=yaw + math.pi / 8.0)
        self._emit_mesh(
            faces,
            v_ring,
            f_ring,
            base_color=chassis_dark,
            edge_color=body_accent,
            ambient=0.40,
            spec_strength=0.30,
        )

        # 2. Armored torso (local +X is forward!)
        _place_local_box(
            0.0, 0.09, 0.0, 0.36, 0.27, 0.40,
            col=body_accent,
            edge=lerp_color(body_accent, (255, 255, 255), 0.45),
            top_scale=0.84,
            spec=0.42,
        )

        # 3. Twin side thruster pods (left/right along local +/-Z)
        for side_z in (-0.23, 0.23):
            _place_local_box(
                -0.02, 0.12, side_z, 0.24, 0.16, 0.09,
                col=(51, 65, 95),
                edge=body_accent,
                top_scale=0.88,
                spec=0.25,
            )

        # 4. Head unit (+X is face front -> face index 4 in _box_mesh is +X right face!)
        _place_local_box(
            0.02, 0.36, 0.0, 0.30, 0.21, 0.32,
            col=head_light,
            edge=(226, 232, 240),
            top_scale=0.88,
            spec=0.50,
            face_cols={4: (18, 28, 48)},  # Dark visor recess on front (+X)
        )

        # 5. Glowing Front Visor Strip protruding slightly on +X face
        _place_local_box(
            0.175, 0.42, 0.0, 0.04, 0.085, 0.23,
            col=visor_col,
            edge=(255, 255, 255),
            emissive=0.92,
        )

        # 6. Top Sensor Antenna + Pulsing Beacon Orb
        _place_local_box(
            -0.04, 0.57, 0.0, 0.04, 0.12, 0.04,
            col=(148, 163, 184),
            edge=None,
            spec=0.25,
        )
        orb_pulse = 0.75 + 0.25 * math.sin(self.time * 6.0)
        orb_col = lerp_color(body_accent, (255, 255, 255), 0.45 * orb_pulse)
        _place_local_box(
            -0.04, 0.69, 0.0, 0.09, 0.09, 0.09,
            col=orb_col,
            edge=(255, 255, 255),
            emissive=0.95,
        )

    # ------------------------------------------------------------------ Floor overlays
    def _draw_floor_tile_and_overlays(
        self,
        surface: pygame.Surface,
        env: GridworldEnv,
        mask: int,
        controller: str,
        accent: Color,
        show_heatmap: bool,
        show_arrows: bool,
        cell_vals: Dict[Tuple[int, int], float],
        vmin: float,
        vmax: float,
        greedy_action_fn: Callable[[int], int],
        edit_obstacles: bool,
    ) -> None:
        """Render the 36 ground tiles (depth-sorted) + Start/Goal pads + 3D Policy Arrows."""
        tile_items: List[Tuple[float, int, int]] = []
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                wx, wz = _cell_center_xz(float(r), float(c))
                rel = np.array([wx, 0.0, wz], dtype=np.float64) - self.camera.eye
                depth = float(np.dot(rel, self.camera.forward))
                tile_items.append((depth, r, c))
        tile_items.sort(key=lambda t: t[0], reverse=True)

        pad = 0.465
        for _, r, c in tile_items:
            pos = (r, c)
            wx, wz = _cell_center_xz(float(r), float(c))
            corners = np.array(
                [
                    [wx - pad, 0.004, wz - pad],
                    [wx + pad, 0.004, wz - pad],
                    [wx + pad, 0.004, wz + pad],
                    [wx - pad, 0.004, wz + pad],
                ],
                dtype=np.float64,
            )
            sx, sy, cz = self.camera.project_points(corners)
            if float(np.min(cz)) <= 0.25:
                continue
            poly = [(int(sx[i]), int(sy[i])) for i in range(4)]

            if pos in env.obstacles:
                fill = (24, 32, 50)
                border = (48, 60, 84)
            elif pos == GOAL_POS:
                fill = TILE_GOAL
                border = ACCENT_EMERALD
            elif show_heatmap and pos in cell_vals:
                norm = (cell_vals[pos] - vmin) / (vmax - vmin + 1e-9)
                fill = lerp_color(TILE_BASE, heatmap_color(norm), 0.76)
                border = lerp_color(fill, (226, 232, 240), 0.18)
            elif pos == START_POS:
                fill = TILE_START
                border = (59, 130, 246)
            else:
                fill = TILE_BASE
                border = (45, 58, 84)

            is_hovered = self.hovered_cell == pos
            if is_hovered:
                fill = lerp_color(fill, (255, 255, 255), 0.16)
                border = ACCENT_AMBER if edit_obstacles else ACCENT_CYAN

            pygame.draw.polygon(surface, fill, poly)
            pygame.draw.polygon(surface, border, poly, width=2 if is_hovered else 1)

            # Start launch-pad inner trim
            if pos == START_POS:
                inner = np.array(
                    [
                        [wx - 0.34, 0.008, wz - 0.34],
                        [wx + 0.34, 0.008, wz - 0.34],
                        [wx + 0.34, 0.008, wz + 0.34],
                        [wx - 0.34, 0.008, wz + 0.34],
                    ],
                    dtype=np.float64,
                )
                isx, isy, icz = self.camera.project_points(inner)
                if float(np.min(icz)) > 0.25:
                    pygame.draw.polygon(surface, (96, 165, 250), [(int(isx[i]), int(isy[i])) for i in range(4)], width=2)

            # 3D Floor Policy Arrow
            if show_arrows and pos not in env.obstacles and pos != GOAL_POS and controller != "human":
                sid = GridworldEnv.encode_state(r, c, mask)
                act = greedy_action_fn(sid)
                dr, dc = ACTION_DELTAS[act]
                # Build an arrow polygon on y = 0.018 pointing in (dc, dr)
                dx, dz = float(dc), float(dr)
                px, pz = -dz, dx  # perpendicular in XZ
                arrow_pts = np.array(
                    [
                        [wx - dx * 0.25 + px * 0.055, 0.018, wz - dz * 0.25 + pz * 0.055],
                        [wx + dx * 0.05 + px * 0.055, 0.018, wz + dz * 0.05 + pz * 0.055],
                        [wx + dx * 0.05 + px * 0.155, 0.018, wz + dz * 0.05 + pz * 0.155],
                        [wx + dx * 0.29,              0.018, wz + dz * 0.29],
                        [wx + dx * 0.05 - px * 0.155, 0.018, wz + dz * 0.05 - pz * 0.155],
                        [wx + dx * 0.05 - px * 0.055, 0.018, wz + dz * 0.05 - pz * 0.055],
                        [wx - dx * 0.25 - px * 0.055, 0.018, wz - dz * 0.25 - pz * 0.055],
                    ],
                    dtype=np.float64,
                )
                asx, asy, acz = self.camera.project_points(arrow_pts)
                if float(np.min(acz)) > 0.25:
                    acol = lerp_color(accent, (255, 255, 255), 0.42)
                    apoly = [(int(asx[i]), int(asy[i])) for i in range(len(arrow_pts))]
                    pygame.draw.polygon(surface, acol, apoly)
                    pygame.draw.polygon(surface, (15, 23, 42), apoly, width=1)

    def _draw_trail_3d(
        self,
        surface: pygame.Surface,
        trail: Sequence[Tuple[int, int]],
        accent: Color,
    ) -> None:
        if len(trail) < 2:
            return
        pts3d = np.array(
            [[*_cell_center_xz(float(r), float(c)), 0.0] for r, c in trail],
            dtype=np.float64,
        )
        # Swap columns so (x, y=0.05, z)
        world = np.zeros((len(trail), 3), dtype=np.float64)
        world[:, 0] = pts3d[:, 0]
        world[:, 1] = 0.055
        world[:, 2] = pts3d[:, 1]
        sx, sy, cz = self.camera.project_points(world)
        if float(np.min(cz)) <= 0.25:
            return
        pts2d = [(int(sx[i]), int(sy[i])) for i in range(len(trail))]
        glow = lerp_color(accent, (255, 255, 255), 0.35)
        pygame.draw.lines(surface, accent, False, pts2d, width=5)
        pygame.draw.lines(surface, glow, False, pts2d, width=2)
        for p in pts2d[:-1]:
            pygame.draw.circle(surface, glow, p, 4)

    def _draw_goal_beam(self, overlay: pygame.Surface, vp_offset: Tuple[int, int]) -> None:
        """Soft vertical emerald light beam rising from the Goal portal."""
        wx, wz = _cell_center_xz(float(GOAL_POS[0]), float(GOAL_POS[1]))
        pulse = 0.78 + 0.22 * math.sin(self.time * 3.5)
        for rad, height, alpha in ((0.28, 1.55, int(42 * pulse)), (0.15, 1.85, int(62 * pulse))):
            # Screen-aligned vertical billboard quad centered on the goal column
            right_xz = np.array([self.camera.right[0], 0.0, self.camera.right[2]], dtype=np.float64)
            rn = float(np.linalg.norm(right_xz))
            if rn < 1e-6:
                continue
            right_xz /= rn
            dx, dz = float(right_xz[0] * rad), float(right_xz[2] * rad)
            quad = np.array(
                [
                    [wx - dx, 0.08, wz - dz],
                    [wx + dx, 0.08, wz + dz],
                    [wx + dx * 0.6, height, wz + dz * 0.6],
                    [wx - dx * 0.6, height, wz - dz * 0.6],
                ],
                dtype=np.float64,
            )
            sx, sy, cz = self.camera.project_points(quad)
            if float(np.min(cz)) <= 0.25:
                continue
            poly = [(int(sx[i]) - vp_offset[0], int(sy[i]) - vp_offset[1]) for i in range(4)]
            pygame.draw.polygon(overlay, (52, 211, 153, alpha), poly)

    def _draw_edge_coordinates(self, surface: pygame.Surface) -> None:
        for c in range(GRID_COLS):
            wx, wz = _cell_center_xz(-0.76, float(c))
            p = self.camera.project_point((wx, 0.02, wz))
            if p:
                draw_text(surface, f"c{c}", (p[0], p[1]), size=10, mono=True, color=TEXT_MUTED, align="center")
        for r in range(GRID_ROWS):
            wx, wz = _cell_center_xz(float(r), -0.76)
            p = self.camera.project_point((wx, 0.02, wz))
            if p:
                draw_text(surface, f"r{r}", (p[0], p[1]), size=10, mono=True, color=TEXT_MUTED, align="center")

    def _draw_floating_labels(
        self,
        surface: pygame.Surface,
        env: GridworldEnv,
        mask: int,
        anim_pos: Sequence[float],
    ) -> None:
        # Start label (offset slightly to outer corner so it never covers the Robot at S)
        sx, sz = _cell_center_xz(float(START_POS[0]), float(START_POS[1]))
        near_start = abs(float(anim_pos[0]) - START_POS[0]) < 0.45 and abs(float(anim_pos[1]) - START_POS[1]) < 0.45
        s_off = (-0.36, 0.04, -0.36) if near_start else (0.0, 0.14, 0.0)
        ps = self.camera.project_point((sx + s_off[0], s_off[1], sz + s_off[2]))
        if ps:
            draw_pill(surface, "S", (ps[0], ps[1]), (37, 99, 235), size=10, pad_x=6, pad_y=2, align="center")

        # Collectible floating badges
        c_rew = float(env.collectible_reward)
        for pos, cid in COLLECTIBLES.items():
            collected = bool(mask & (1 << cid))
            wx, wz = _cell_center_xz(float(pos[0]), float(pos[1]))
            if not collected:
                p = self.camera.project_point((wx, 0.88, wz))
                if p:
                    tag = f"C{cid} +{c_rew:g}" if c_rew > 0 else f"C{cid} +0"
                    bg = (146, 64, 14) if c_rew > 0 else (71, 85, 105)
                    draw_pill(surface, tag, (p[0], p[1]), bg, size=10, pad_x=5, pad_y=2, align="center")
            else:
                p = self.camera.project_point((wx, 0.16, wz))
                if p:
                    draw_text(surface, f"C{cid} ok", (p[0], p[1]), size=10, color=TEXT_MUTED, align="center")

        # Goal badge
        gx, gz = _cell_center_xz(float(GOAL_POS[0]), float(GOAL_POS[1]))
        pg = self.camera.project_point((gx, 1.04, gz))
        if pg:
            draw_pill(surface, "GOAL +10", (pg[0], pg[1]), (6, 95, 70), size=10, pad_x=6, pad_y=2, align="center")

    # ------------------------------------------------------------------ main render entry
    def render(
        self,
        surface: pygame.Surface,
        viewport: pygame.Rect,
        env: GridworldEnv,
        state_id: int,
        anim_pos: Sequence[float],
        controller: str,
        accent: Color,
        show_heatmap: bool,
        show_arrows: bool,
        show_trail: bool,
        trail: Sequence[Tuple[int, int]],
        cell_vals: Dict[Tuple[int, int], float],
        vmin: float,
        vmax: float,
        greedy_action_fn: Callable[[int], int],
        collision_flash: float,
        edit_obstacles: bool,
        mouse_pos: Tuple[int, int],
    ) -> None:
        """Render the complete 3D arena clipped cleanly inside ``viewport``."""
        self.camera.bind_viewport(viewport)
        self.hovered_cell = self.camera.pick_cell(mouse_pos[0], mouse_pos[1])

        prev_clip = surface.get_clip()
        surface.set_clip(viewport)
        try:
            self._draw_backdrop(surface, viewport)
            _, _, mask = GridworldEnv.decode_state(state_id)

            # 1) Floating Arena Platform (base slab)
            plinth_faces: List[_Face3D] = []
            self._build_board_plinth(plinth_faces)
            plinth_faces.sort(key=lambda f: f.depth, reverse=True)
            for f in plinth_faces:
                pygame.draw.polygon(surface, f.color, f.pts_2d)
                if f.edge_color:
                    pygame.draw.polygon(surface, f.edge_color, f.pts_2d, width=f.edge_width)

            # 2) Ground Grid Tiles + Heatmap + 3D Floor Policy Arrows
            self._draw_floor_tile_and_overlays(
                surface=surface,
                env=env,
                mask=mask,
                controller=controller,
                accent=accent,
                show_heatmap=show_heatmap,
                show_arrows=show_arrows,
                cell_vals=cell_vals,
                vmin=vmin,
                vmax=vmax,
                greedy_action_fn=greedy_action_fn,
                edit_obstacles=edit_obstacles,
            )

            # 3) Translucent contact shadows on the floor (reuse cached SRCALPHA surface)
            vp_size = (viewport.width, viewport.height)
            if self._alpha_surf is None or self._alpha_size != vp_size:
                self._alpha_surf = pygame.Surface(vp_size, pygame.SRCALPHA)
                self._alpha_size = vp_size
            shadow_surf = self._alpha_surf
            shadow_surf.fill((0, 0, 0, 0))
            vp_off = (viewport.x, viewport.y)
            for pos in env.obstacles:
                wx, wz = _cell_center_xz(float(pos[0]), float(pos[1]))
                self._draw_shadow_disc(shadow_surf, vp_off, wx + 0.05, wz - 0.04, 0.45, alpha=110)
            for pos, cid in COLLECTIBLES.items():
                if not (mask & (1 << cid)):
                    wx, wz = _cell_center_xz(float(pos[0]), float(pos[1]))
                    self._draw_shadow_disc(shadow_surf, vp_off, wx, wz, 0.24, alpha=85)
            # Robot shadow (shrinks slightly during jump hop)
            rx, rz = _cell_center_xz(float(anim_pos[0]), float(anim_pos[1]))
            hop_scale = 1.0 - 0.22 * math.sin(self.hop_phase * math.pi)
            self._draw_shadow_disc(shadow_surf, vp_off, rx, rz, 0.34 * hop_scale, alpha=135)
            # Subtle glowing hover aura under robot
            self._draw_shadow_disc(shadow_surf, vp_off, rx, rz, 0.38, alpha=52, color=accent)
            surface.blit(shadow_surf, viewport.topleft)

            # 4) Elevated glowing 3D trail
            if show_trail:
                self._draw_trail_3d(surface, trail, accent)

            # 5) All 3D Objects (Obstacles, Collectibles, Goal Monument, Robot Agent)
            obj_faces: List[_Face3D] = []
            for pos in env.obstacles:
                self._build_obstacle_pillar(obj_faces, pos[0], pos[1], is_custom=(pos not in OBSTACLES))

            c_rew = float(env.collectible_reward)
            for pos, cid in COLLECTIBLES.items():
                self._build_collectible_crystal(
                    obj_faces,
                    pos[0],
                    pos[1],
                    cid=cid,
                    collected=bool(mask & (1 << cid)),
                    reward_value=c_rew,
                )

            self._build_goal_monument(obj_faces, GOAL_POS[0], GOAL_POS[1])
            self._build_robot_agent(
                obj_faces,
                anim_row=float(anim_pos[0]),
                anim_col=float(anim_pos[1]),
                accent=accent,
                collision_flash=collision_flash,
            )

            # Painter's algorithm back-to-front depth sort
            obj_faces.sort(key=lambda f: f.depth, reverse=True)
            for f in obj_faces:
                pygame.draw.polygon(surface, f.color, f.pts_2d)
                if f.edge_color:
                    pygame.draw.polygon(surface, f.edge_color, f.pts_2d, width=f.edge_width)

            # 6) Translucent Goal Light Beam (reuses cached SRCALPHA surface)
            shadow_surf.fill((0, 0, 0, 0))
            self._draw_goal_beam(shadow_surf, vp_off)
            surface.blit(shadow_surf, viewport.topleft)

            # 7) 3D Particle bursts
            for p in self.particles:
                proj = self.camera.project_point((p.x, p.y, p.z))
                if proj:
                    frac = max(0.0, p.life / max(1e-6, p.max_life))
                    rad = max(1, int(p.size * frac))
                    pygame.draw.circle(surface, p.color, (proj[0], proj[1]), rad)

            # 8) Crisp floating badges & edge coordinates
            self._draw_edge_coordinates(surface)
            self._draw_floating_labels(surface, env, mask, anim_pos)

            # 9) Hover inspector chip in top-left of 3D viewport
            if self.hovered_cell is not None:
                hr, hc = self.hovered_cell
                if (hr, hc) in env.obstacles:
                    htxt = f"Cell ({hr},{hc}) • OBSTACLE"
                elif (hr, hc) == GOAL_POS:
                    htxt = f"Cell ({hr},{hc}) • GOAL (+10.0)"
                elif (hr, hc) in cell_vals:
                    htxt = f"Cell ({hr},{hc}) • Value: {cell_vals[(hr, hc)]:.2f}"
                else:
                    htxt = f"Cell ({hr},{hc})"
                draw_pill(
                    surface,
                    htxt,
                    (viewport.x + 12, viewport.y + 10),
                    (15, 23, 42),
                    fg=ACCENT_CYAN,
                    size=11,
                    pad_x=9,
                    pad_y=4,
                )

            # Subtle viewport inner border
            pygame.draw.rect(surface, (42, 56, 86), viewport, width=1, border_radius=10)
        finally:
            surface.set_clip(prev_clip)
