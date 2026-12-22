"""Stylized 3D Sky-Island game renderer, juicy animations & high-FPS engine for GridIsExist Studio.

Designed for playful stylized game aesthetics (Monument Valley / Nintendo 3D feel)
while maintaining ultra-high frame rates (120-200+ FPS raw in pure Pygame + NumPy):
- Batched NumPy floor-tile & arrow projection + scalar face shading + cached clouds/backdrop
- Warm twilight sunset sky with drifting stylized clouds & floating sandstone sky-island base
- Expressive 3D Game Hero Bot with blinking eyes, hop-arc jump, squash-and-stretch landing,
  idle breathing, slip 360° spin, collision recoil + micro camera shake
- Stylized terracotta stone obstacle towers, radiant golden spinning gem collectibles,
  holographic emerald-gold Victory Shrine portal with light beam
- Expanding 3D floor ripple rings, 3D floating score popups (+2.0!, GOAL +10!, SLIP!, -0.5),
  and multi-color confetti/spark particle bursts
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
    TEXT_MUTED,
    TEXT_PRIMARY,
    TILE_BASE,
    TILE_GOAL,
    TILE_START,
    draw_pill,
    draw_text,
    heatmap_color,
    lerp_color,
)

Vec3 = Tuple[float, float, float]
Color = Tuple[int, int, int]

# Warm sunlit key light + soft lavender sky fill light (+Y up, +X right, +Z south)
_KEY_LIGHT = np.array([-0.46, 0.82, 0.34], dtype=np.float64)
_KEY_LIGHT /= np.linalg.norm(_KEY_LIGHT)
_FILL_LIGHT = np.array([0.60, 0.38, -0.70], dtype=np.float64)
_FILL_LIGHT /= np.linalg.norm(_FILL_LIGHT)
_KLX, _KLY, _KLZ = float(_KEY_LIGHT[0]), float(_KEY_LIGHT[1]), float(_KEY_LIGHT[2])
_FLX, _FLY, _FLZ = float(_FILL_LIGHT[0]), float(_FILL_LIGHT[1]), float(_FILL_LIGHT[2])

# Precomputed unit circle for fast shadows & ripples (10-sided)
_RING_SIDES = 10
_RING_COS = np.array([math.cos(2.0 * math.pi * i / _RING_SIDES) for i in range(_RING_SIDES)], dtype=np.float64)
_RING_SIN = np.array([math.sin(2.0 * math.pi * i / _RING_SIDES) for i in range(_RING_SIDES)], dtype=np.float64)

# Precomputed 36 floor tile quads (144x3) and centers (36x3) for ONE batched projection per frame
_TILE_PAD = 0.468
_TILE_CORNERS_WORLD = np.zeros((GRID_ROWS * GRID_COLS * 4, 3), dtype=np.float64)
_TILE_CENTERS_WORLD = np.zeros((GRID_ROWS * GRID_COLS, 3), dtype=np.float64)
for _r in range(GRID_ROWS):
    for _c in range(GRID_COLS):
        _idx = _r * GRID_COLS + _c
        _wx = _c - (GRID_COLS - 1) * 0.5
        _wz = _r - (GRID_ROWS - 1) * 0.5
        _TILE_CENTERS_WORLD[_idx] = (_wx, 0.0, _wz)
        _base = _idx * 4
        _TILE_CORNERS_WORLD[_base + 0] = (_wx - _TILE_PAD, 0.004, _wz - _TILE_PAD)
        _TILE_CORNERS_WORLD[_base + 1] = (_wx + _TILE_PAD, 0.004, _wz - _TILE_PAD)
        _TILE_CORNERS_WORLD[_base + 2] = (_wx + _TILE_PAD, 0.004, _wz + _TILE_PAD)
        _TILE_CORNERS_WORLD[_base + 3] = (_wx - _TILE_PAD, 0.004, _wz + _TILE_PAD)

# Camera presets calibrated so all 4 sky-island corners fit with clean framing
CAMERA_PRESETS: Dict[str, Tuple[float, float, float]] = {
    "hero": (-26.0, 40.0, 11.4),
    "iso": (-42.0, 38.0, 11.3),
    "low": (-22.0, 26.0, 11.2),
    "top3d": (-6.0, 62.0, 10.7),
}

# Action -> hero facing angle (radians in XZ where 0 = +X RIGHT, +pi/2 = +Z DOWN)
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
    ambient: float = 0.42,
    spec_strength: float = 0.0,
    spec_power: float = 16.0,
    emissive: float = 0.0,
) -> Color:
    """Fast warm-sunlit scalar shading with soft lavender shadows & specular sheen."""
    if emissive >= 1.0:
        return base
    ndotl = nx * _KLX + ny * _KLY + nz * _KLZ
    if ndotl < 0.0:
        ndotl = 0.0
    rim = nx * _FLX + ny * _FLY + nz * _FLZ
    rim = rim * 0.24 if rim > 0.0 else 0.0
    intensity = ambient + (1.0 - ambient) * (0.86 * ndotl + rim)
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

    # Warm sunlight tint on lit faces, subtle twilight plum tint in shadows
    r = base[0] * intensity + 255.0 * spec
    g = base[1] * intensity + 248.0 * spec
    b = base[2] * intensity + 235.0 * spec
    if intensity < 0.58:
        sh = 0.58 - intensity
        r += sh * 10.0
        b += sh * 22.0
    return _clamp_color(r, g, b)


def _cell_center_xz(row: float, col: float) -> Tuple[float, float]:
    """Map continuous grid coordinates (row, col) to world (x, z)."""
    return (col - (GRID_COLS - 1) * 0.5, row - (GRID_ROWS - 1) * 0.5)


def _rotate_y_points(pts: np.ndarray, yaw: float) -> np.ndarray:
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
class _Ripple3D:
    x: float
    z: float
    color: Color
    life: float
    max_life: float
    max_radius: float


@dataclass
class _Popup3D:
    text: str
    x: float
    y: float
    z: float
    color: Color
    bg: Color
    life: float
    max_life: float


@dataclass
class _Face3D:
    depth: float
    pts_2d: List[Tuple[int, int]]
    color: Color
    edge_color: Optional[Color] = None
    edge_width: int = 1


class Camera3D:
    """Smooth orbital perspective camera with subtle impact screen-shake support."""

    def __init__(self) -> None:
        self.yaw_deg: float = -26.0
        self.pitch_deg: float = 40.0
        self.distance: float = 11.4
        self.target: np.ndarray = np.array([0.0, 0.06, 0.0], dtype=np.float64)
        self.fov_deg: float = 42.0
        self.auto_orbit: bool = False
        self.preset_name: str = "hero"

        self._target_yaw: float = self.yaw_deg
        self._target_pitch: float = self.pitch_deg
        self._target_dist: float = self.distance
        self._shake_offset: np.ndarray = np.zeros(3, dtype=np.float64)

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

    def update(self, dt: float, shake_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        if self.auto_orbit:
            self._target_yaw = (self._target_yaw + dt * 20.0 + 180.0) % 360.0 - 180.0

        diff = ((self._target_yaw - self.yaw_deg + 180.0) % 360.0) - 180.0
        rate = min(1.0, dt * 11.0)
        self.yaw_deg = ((self.yaw_deg + diff * rate + 180.0) % 360.0) - 180.0
        self.pitch_deg += (self._target_pitch - self.pitch_deg) * rate
        self.distance += (self._target_dist - self.distance) * rate
        self._shake_offset[0], self._shake_offset[1], self._shake_offset[2] = shake_vec
        self._update_basis()

    def _update_basis(self) -> None:
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        cp = math.cos(pitch)
        sp = math.sin(pitch)
        sy = math.sin(yaw)
        cy = math.cos(yaw)

        tgt = self.target + self._shake_offset
        self.eye = tgt + np.array(
            [self.distance * cp * sy, self.distance * sp, self.distance * cp * cy],
            dtype=np.float64,
        )
        fwd = tgt - self.eye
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
        rel = pts - self.eye
        cx = rel @ self.right
        cy = rel @ self.up
        cz = rel @ self.forward
        safe_z = np.maximum(cz, 0.15)
        vp = self._last_viewport
        inv_z = self._focal / safe_z
        sx = vp.centerx + cx * inv_z
        sy = vp.centery - cy * inv_z
        return sx, sy, cz

    def project_point(self, pt: Vec3) -> Optional[Tuple[int, int, float]]:
        rx = pt[0] - float(self.eye[0])
        ry = pt[1] - float(self.eye[1])
        rz = pt[2] - float(self.eye[2])
        cz = rx * float(self.forward[0]) + ry * float(self.forward[1]) + rz * float(self.forward[2])
        if cz <= 0.15:
            return None
        cx = rx * float(self.right[0]) + ry * float(self.right[1]) + rz * float(self.right[2])
        cy = rx * float(self.up[0]) + ry * float(self.up[1]) + rz * float(self.up[2])
        vp = self._last_viewport
        inv_z = self._focal / cz
        return (int(vp.centerx + cx * inv_z), int(vp.centery - cy * inv_z), cz)

    def pick_cell(self, mx: int, my: int) -> Optional[Tuple[int, int]]:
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
    hx, hz = wx * 0.5, wz * 0.5
    tx, tz = hx * top_scale, hz * top_scale
    y0, y1 = cy_bot, cy_bot + h
    verts = np.array(
        [
            [cx - hx, y0, cz - hz],
            [cx + hx, y0, cz - hz],
            [cx + hx, y0, cz + hz],
            [cx - hx, y0, cz + hz],
            [cx - tx, y1, cz - tz],
            [cx + tx, y1, cz - tz],
            [cx + tx, y1, cz + tz],
            [cx - tx, y1, cz + tz],
        ],
        dtype=np.float64,
    )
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
    y1 = y0 + h
    verts = []
    for i in range(sides):
        ang = phase + (2.0 * math.pi * i) / sides
        verts.append([cx + r_bot * math.cos(ang), y0, cz + r_bot * math.sin(ang)])
    for i in range(sides):
        ang = phase + (2.0 * math.pi * i) / sides
        verts.append([cx + r_top * math.cos(ang), y1, cz + r_top * math.sin(ang)])
    v_arr = np.array(verts, dtype=np.float64)

    faces: List[Tuple[int, ...]] = [tuple(sides + i for i in range(sides - 1, -1, -1))]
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
    local = np.array(
        [
            [0.0, height_half, 0.0],
            [0.0, -height_half, 0.0],
            [radius, 0.0, 0.0],
            [0.0, 0.0, radius],
            [-radius, 0.0, 0.0],
            [0.0, 0.0, -radius],
        ],
        dtype=np.float64,
    )
    rot = _rotate_y_points(local, yaw)
    rot[:, 0] += cx
    rot[:, 1] += cy
    rot[:, 2] += cz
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


def _make_cloud_sprite(width: int, height: int, tint: Color, alpha: int) -> pygame.Surface:
    """Create a soft, puffy stylized game cloud sprite once for fast blitting."""
    surf = pygame.Surface((width, height), pygame.SRCALPHA)
    col = (*tint, alpha)
    hi = (*lerp_color(tint, (255, 245, 238), 0.45), min(255, alpha + 22))
    cy = int(height * 0.64)
    puffs = [
        (0.24, 0.64, 0.24),
        (0.42, 0.48, 0.30),
        (0.62, 0.52, 0.28),
        (0.78, 0.66, 0.20),
    ]
    for fx, fy, fr in puffs:
        r = max(4, int(height * fr))
        pygame.draw.circle(surf, col, (int(width * fx), int(height * fy)), r)
    pygame.draw.rect(
        surf,
        col,
        pygame.Rect(int(width * 0.22), cy - int(height * 0.14), int(width * 0.56), int(height * 0.30)),
        border_radius=max(3, height // 5),
    )
    # Soft sunlit upper highlight puff
    pygame.draw.circle(surf, hi, (int(width * 0.43), int(height * 0.42)), max(3, int(height * 0.20)))
    return surf


class Gridworld3DRenderer:
    """Playful Stylized 3D Sky-Island Arena Renderer built for 120+ FPS."""

    def __init__(self) -> None:
        self.camera = Camera3D()
        self.time: float = 0.0
        self.robot_yaw: float = _ACTION_YAW[DOWN]
        self.target_robot_yaw: float = _ACTION_YAW[DOWN]

        # Juicy character animation states
        self.hop_phase: float = 0.0       # 1 -> 0 jump arc
        self.land_squash: float = 0.0     # 1 -> 0 spring squash upon landing
        self.slip_spin: float = 0.0       # extra 360° spin on V2 slip
        self.recoil_phase: float = 0.0    # 1 -> 0 bump-back on obstacle hit
        self.shake_timer: float = 0.0     # subtle camera impact shake
        self.victory_bounce: float = 0.0  # celebratory hop loop on Goal

        self.particles: List[_Particle3D] = []
        self.ripples: List[_Ripple3D] = []
        self.popups: List[_Popup3D] = []
        self.hovered_cell: Optional[Tuple[int, int]] = None

        # Pre-baked twinkling twilight stars
        rng = random.Random(322)
        self._stars: List[Tuple[float, float, int, float]] = [
            (rng.random(), rng.random() * 0.46, rng.randint(1, 2), rng.uniform(0.0, 6.28))
            for _ in range(36)
        ]

        # Drifting stylized clouds: (x_norm, y_norm, speed, width, height, tint, alpha)
        self._clouds: List[Tuple[float, float, float, pygame.Surface]] = [
            (0.12, 0.18, 0.014, _make_cloud_sprite(116, 46, (242, 186, 198), 46)),
            (0.68, 0.12, 0.010, _make_cloud_sprite(138, 52, (218, 178, 224), 40)),
            (0.42, 0.28, 0.018, _make_cloud_sprite(92, 36, (255, 206, 182), 38)),
            (0.84, 0.34, 0.012, _make_cloud_sprite(108, 42, (238, 174, 198), 34)),
        ]

        self._bg_cache: Dict[Tuple[int, int], pygame.Surface] = {}
        self._alpha_surf: Optional[pygame.Surface] = None
        self._alpha_size: Tuple[int, int] = (0, 0)

    # ------------------------------------------------------------------ animation triggers
    def reset_effects(self) -> None:
        self.particles.clear()
        self.ripples.clear()
        self.popups.clear()
        self.hop_phase = 0.0
        self.land_squash = 0.0
        self.slip_spin = 0.0
        self.recoil_phase = 0.0
        self.shake_timer = 0.0
        self.victory_bounce = 0.0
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
        reward: float = 0.0,
    ) -> None:
        if action in _ACTION_YAW:
            self.target_robot_yaw = _ACTION_YAW[action]
        wx, wz = _cell_center_xz(float(new_row), float(new_col))

        if moved:
            self.hop_phase = 1.0
            self.ripples.append(_Ripple3D(wx, wz, (255, 245, 220), 0.36, 0.36, 0.44))

        if collision:
            self.recoil_phase = 1.0
            self.shake_timer = 0.22
            self._spawn_burst(wx, 0.45, wz, ACCENT_ROSE, count=14, speed=1.8)
            self.ripples.append(_Ripple3D(wx, wz, ACCENT_ROSE, 0.45, 0.45, 0.58))
            self.popups.append(_Popup3D(f"{reward:+.1f}", wx, 0.92, wz, (255, 240, 245), (190, 38, 76), 0.85, 0.85))

        if slipped:
            self.slip_spin = math.pi * 2.0
            self._spawn_burst(wx, 0.36, wz, ACCENT_AMBER, count=12, speed=1.5)
            self.ripples.append(_Ripple3D(wx, wz, ACCENT_AMBER, 0.50, 0.50, 0.62))
            self.popups.append(_Popup3D("SLIP!", wx, 1.05, wz, (30, 20, 10), ACCENT_AMBER, 0.95, 0.95))

        if collected_now:
            self._spawn_burst(wx, 0.48, wz, (255, 222, 89), count=22, speed=2.4)
            self.ripples.append(_Ripple3D(wx, wz, ACCENT_AMBER, 0.60, 0.60, 0.82))
            label = f"+{reward:g}!" if reward > 0 else "C +0"
            bg = (186, 114, 14) if reward > 0 else (88, 86, 118)
            self.popups.append(_Popup3D(label, wx, 0.96, wz, (255, 252, 235), bg, 1.10, 1.10))

        if goal_reached:
            self.victory_bounce = 1.0
            confetti = (ACCENT_AMBER, ACCENT_EMERALD, ACCENT_ROSE, ACCENT_CYAN, ACCENT_PRIMARY)
            for col in confetti:
                self._spawn_burst(wx, 0.62, wz, col, count=9, speed=2.8)
            self.ripples.append(_Ripple3D(wx, wz, ACCENT_EMERALD, 0.85, 0.85, 1.10))
            self.popups.append(_Popup3D("GOAL +10!", wx, 1.12, wz, (240, 255, 248), (16, 148, 102), 1.50, 1.50))

    def _spawn_burst(
        self, x: float, y: float, z: float, color: Color, count: int = 14, speed: float = 1.8
    ) -> None:
        for _ in range(count):
            ang = random.uniform(0.0, 2.0 * math.pi)
            spd = random.uniform(0.35, 1.0) * speed
            vy = random.uniform(1.0, 2.4) * (speed * 0.65)
            tint = lerp_color(color, (255, 255, 255), random.uniform(0.0, 0.35))
            life = random.uniform(0.45, 0.95)
            self.particles.append(
                _Particle3D(
                    x=x + random.uniform(-0.10, 0.10),
                    y=y + random.uniform(-0.04, 0.12),
                    z=z + random.uniform(-0.10, 0.10),
                    vx=math.cos(ang) * spd,
                    vy=vy,
                    vz=math.sin(ang) * spd,
                    color=tint,
                    life=life,
                    max_life=life,
                    size=random.uniform(2.8, 5.5),
                )
            )

    def update(self, dt: float) -> None:
        dt = min(0.05, max(0.0, dt))
        self.time += dt

        # Micro camera shake on collision
        shake = (0.0, 0.0, 0.0)
        if self.shake_timer > 0.0:
            self.shake_timer = max(0.0, self.shake_timer - dt)
            amp = 0.085 * (self.shake_timer / 0.22)
            shake = (
                math.sin(self.time * 88.0) * amp,
                math.cos(self.time * 72.0) * amp * 0.5,
                math.sin(self.time * 64.0) * amp * 0.6,
            )
        self.camera.update(dt, shake_vec=shake)

        # Smooth facing turn
        diff = ((self.target_robot_yaw - self.robot_yaw + math.pi) % (2.0 * math.pi)) - math.pi
        self.robot_yaw += diff * min(1.0, dt * 16.0)

        # Hop -> triggers spring landing squash on touchdown
        if self.hop_phase > 0.0:
            self.hop_phase = max(0.0, self.hop_phase - dt * 5.6)
            if self.hop_phase == 0.0:
                self.land_squash = 1.0
        if self.land_squash > 0.0:
            self.land_squash = max(0.0, self.land_squash - dt * 5.0)
        if self.slip_spin > 0.0:
            self.slip_spin = max(0.0, self.slip_spin - dt * 10.5)
        if self.recoil_phase > 0.0:
            self.recoil_phase = max(0.0, self.recoil_phase - dt * 5.2)

        # Particles
        if self.particles:
            alive_p: List[_Particle3D] = []
            for p in self.particles:
                p.life -= dt
                if p.life > 0.0:
                    p.vy -= 4.6 * dt
                    p.x += p.vx * dt
                    p.y = max(0.03, p.y + p.vy * dt)
                    p.z += p.vz * dt
                    alive_p.append(p)
            self.particles = alive_p

        # Floor ripples
        if self.ripples:
            self.ripples = [r for r in self.ripples if (setattr(r, "life", r.life - dt) or True) and r.life > 0.0]

        # Floating 3D popups
        if self.popups:
            alive_pop: List[_Popup3D] = []
            for pop in self.popups:
                pop.life -= dt
                if pop.life > 0.0:
                    pop.y += dt * 0.65
                    alive_pop.append(pop)
            self.popups = alive_pop

    # ------------------------------------------------------------------ Fast scalar mesh emitter
    def _emit_mesh(
        self,
        faces_out: List[_Face3D],
        verts: np.ndarray,
        face_indices: Sequence[Sequence[int]],
        base_color: Color,
        edge_color: Optional[Color] = None,
        edge_width: int = 1,
        ambient: float = 0.42,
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

    # ------------------------------------------------------------------ Twilight Sunset Backdrop
    def _draw_backdrop(self, surface: pygame.Surface, vp: pygame.Rect) -> None:
        key = (vp.width, vp.height)
        if key not in self._bg_cache:
            w, h = max(1, vp.width), max(1, vp.height)
            bg = pygame.Surface((w, h))
            # Sunset sky gradient: Starlit Plum -> Twilight Violet -> Warm Sunset Rose -> Deep Horizon
            c0 = (22, 18, 52)
            c1 = (54, 34, 86)
            c2 = (118, 62, 102)
            c3 = (46, 30, 68)
            for y in range(h):
                t = y / float(h)
                if t < 0.36:
                    col = lerp_color(c0, c1, t / 0.36)
                elif t < 0.68:
                    col = lerp_color(c1, c2, (t - 0.36) / 0.32)
                else:
                    col = lerp_color(c2, c3, (t - 0.68) / 0.32)
                pygame.draw.line(bg, col, (0, y), (w, y))

            # Warm golden-peach sunset glow halo behind the floating island (cached once!)
            glow = pygame.Surface((w, h), pygame.SRCALPHA)
            sun_x, sun_y = int(w * 0.52), int(h * 0.44)
            max_r = int(min(w, h) * 0.56)
            for step in range(11, 0, -1):
                frac = step / 11.0
                rad = int(max_r * frac)
                col = lerp_color((255, 198, 128), (214, 104, 148), frac)
                alpha = int(16 * (1.0 - frac * 0.58))
                pygame.draw.circle(glow, (*col, alpha), (sun_x, sun_y), rad)
            bg.blit(glow, (0, 0))
            self._bg_cache[key] = bg

        surface.blit(self._bg_cache[key], vp.topleft)

        # Twinkling warm stars in upper sky (ultra fast)
        vx0, vy0, vw, vh = vp.x, vp.y, vp.width, vp.height
        t = self.time
        for fx, fy, rad, phase in self._stars:
            tw = 0.62 + 0.38 * math.sin(t * 2.4 + phase)
            bri = int(175 + 75 * tw)
            pygame.draw.circle(surface, (bri, int(bri * 0.94), min(255, bri + 12)), (vx0 + int(fx * vw), vy0 + int(fy * vh)), rad)

        # Gently drifting stylized sunset clouds (4 cached blits = <0.1 ms!)
        for x0, y_norm, spd, cloud_surf in self._clouds:
            cw = cloud_surf.get_width()
            cx = int(((x0 + t * spd) % 1.28 - 0.14) * vw) + vx0 - cw // 2
            cy = vy0 + int(y_norm * vh)
            surface.blit(cloud_surf, (cx, cy))

    def _draw_shadow_disc(
        self,
        overlay: pygame.Surface,
        vp_offset: Tuple[int, int],
        wx: float,
        wz: float,
        radius: float,
        alpha: int = 105,
        color: Color = (28, 16, 44),
    ) -> None:
        pts = np.empty((_RING_SIDES, 3), dtype=np.float64)
        pts[:, 0] = wx + radius * _RING_COS
        pts[:, 1] = 0.011
        pts[:, 2] = wz + radius * _RING_SIN
        sx, sy, cz = self.camera.project_points(pts)
        if float(np.min(cz)) <= 0.25:
            return
        ox, oy = vp_offset
        sx_l, sy_l = sx.tolist(), sy.tolist()
        poly = [(int(sx_l[i]) - ox, int(sy_l[i]) - oy) for i in range(_RING_SIDES)]
        pygame.draw.polygon(overlay, (*color, alpha), poly)

    # ------------------------------------------------------------------ 3D Stylized Models
    def _build_board_plinth(self, faces: List[_Face3D]) -> None:
        """Floating Sky-Island Stone & Terracotta Platform."""
        # Lower tapered warm terracotta-rock island underside
        v_low, f_low = _box_mesh(0.0, -0.42, 0.0, 6.08, 0.28, 6.08, top_scale=1.06)
        self._emit_mesh(
            faces,
            v_low,
            f_low,
            base_color=(122, 74, 82),
            edge_color=(86, 50, 62),
            ambient=0.44,
            depth_bias=0.35,
        )
        # Upper warm cream-sandstone deck ledge framing the 6x6 tiles
        v_top, f_top = _box_mesh(0.0, -0.14, 0.0, 6.48, 0.14, 6.48, top_scale=0.985)
        self._emit_mesh(
            faces,
            v_top,
            f_top,
            base_color=(232, 214, 188),
            edge_color=(255, 240, 215),
            ambient=0.52,
            face_colors={0: (52, 46, 84)},
            depth_bias=0.25,
        )

    def _build_obstacle_pillar(
        self,
        faces: List[_Face3D],
        row: int,
        col: int,
        is_custom: bool,
    ) -> None:
        """Stylized Monument-Valley Sandstone Fortress Tower (or Amethyst Magic Block)."""
        wx, wz = _cell_center_xz(float(row), float(col))
        if is_custom:
            body_col = (146, 62, 206)
            cap_col = (196, 98, 252)
            edge_col = (255, 218, 102)
            top_accent = (232, 168, 255)
        else:
            body_col = (94, 86, 134)
            cap_col = (198, 108, 104)
            edge_col = (232, 178, 160)
            top_accent = (238, 154, 134)

        # Tier 1: sculpted stone column
        v1, f1 = _box_mesh(wx, 0.01, wz, 0.84, 0.50, 0.84, top_scale=0.92)
        self._emit_mesh(
            faces,
            v1,
            f1,
            base_color=body_col,
            edge_color=(68, 60, 102) if not is_custom else edge_col,
            ambient=0.46,
            spec_strength=0.14,
            face_colors={0: cap_col},
        )
        # Tier 2: warm terracotta temple roof cap
        v2, f2 = _box_mesh(wx, 0.51, wz, 0.78, 0.16, 0.78, top_scale=0.70)
        self._emit_mesh(
            faces,
            v2,
            f2,
            base_color=cap_col,
            edge_color=edge_col,
            ambient=0.50,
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
        """Bronze-gold floor socket + radiant spinning golden Star-Gem."""
        wx, wz = _cell_center_xz(float(row), float(col))
        sock_col = (108, 100, 132) if collected else ((214, 152, 54) if reward_value > 0.0 else (136, 134, 156))
        v_s, f_s = _prism_mesh(wx, 0.01, wz, 0.30, 0.24, 0.055, sides=8)
        self._emit_mesh(
            faces,
            v_s,
            f_s,
            base_color=sock_col,
            edge_color=(255, 236, 158) if (not collected and reward_value > 0.0) else (154, 148, 180),
            ambient=0.54,
        )
        if collected:
            return

        bob = 0.44 + 0.085 * math.sin(self.time * 3.6 + cid * 1.7)
        spin = self.time * 2.2 + cid * 1.2
        crys_col = (255, 198, 42) if reward_value > 0.0 else (196, 204, 220)
        crys_edge = (255, 252, 224) if reward_value > 0.0 else (238, 242, 248)
        v_c, f_c = _octahedron_mesh(wx, bob, wz, radius=0.23, height_half=0.32, yaw=spin)
        self._emit_mesh(
            faces,
            v_c,
            f_c,
            base_color=crys_col,
            edge_color=crys_edge,
            ambient=0.58,
            spec_strength=0.85,
            emissive=0.58 if reward_value > 0.0 else 0.36,
        )

    def _build_goal_monument(self, faces: List[_Face3D], row: int, col: int) -> None:
        """Victory Shrine Portal: mint-gold stepped pad, ivory pillars & emerald star beacon."""
        wx, wz = _cell_center_xz(float(row), float(col))
        v_pad, f_pad = _prism_mesh(wx, 0.01, wz, 0.43, 0.34, 0.085, sides=8)
        self._emit_mesh(
            faces,
            v_pad,
            f_pad,
            base_color=(42, 214, 156),
            edge_color=(220, 255, 240),
            ambient=0.58,
            emissive=0.52,
        )
        # Four warm ivory pillars with glowing emerald lantern caps
        for dx, dz in ((-0.33, -0.33), (0.33, -0.33), (0.33, 0.33), (-0.33, 0.33)):
            vp, fp = _box_mesh(wx + dx, 0.09, wz + dz, 0.11, 0.44, 0.11, top_scale=0.68)
            self._emit_mesh(
                faces,
                vp,
                fp,
                base_color=(224, 218, 206),
                edge_color=(72, 232, 176),
                ambient=0.52,
                spec_strength=0.35,
                face_colors={0: (110, 250, 202)},
            )
        bob = 0.58 + 0.08 * math.sin(self.time * 3.0)
        v_g, f_g = _octahedron_mesh(wx, bob, wz, radius=0.21, height_half=0.29, yaw=-self.time * 2.4)
        self._emit_mesh(
            faces,
            v_g,
            f_g,
            base_color=(62, 238, 178),
            edge_color=(255, 255, 240),
            ambient=0.64,
            spec_strength=0.88,
            emissive=0.78,
        )

    def _build_robot_agent(
        self,
        faces: List[_Face3D],
        anim_row: float,
        anim_col: float,
        accent: Color,
        collision_flash: float,
    ) -> None:
        """Cute Stylized 3D Game Hero Bot with Squash & Stretch, Hop, Lean & Blinking Eyes."""
        wx, wz = _cell_center_xz(anim_row, anim_col)
        yaw = self.robot_yaw + self.slip_spin

        # Collision recoil pushback + shake
        if self.recoil_phase > 0.0:
            back = math.sin(self.recoil_phase * math.pi) * 0.14
            wx -= math.cos(self.robot_yaw) * back
            wz -= math.sin(self.robot_yaw) * back
        if collision_flash > 0.0:
            shake = math.sin(self.time * 58.0) * 0.045 * collision_flash
            wx += shake
            wz -= shake * 0.6

        # Jump arc + celebratory victory hop + idle breathing
        hop_arc = math.sin(self.hop_phase * math.pi)
        hop_y = hop_arc * 0.28
        if self.victory_bounce > 0.0:
            hop_y += abs(math.sin(self.time * 6.5)) * 0.20
        idle_breath = math.sin(self.time * 4.4)
        base_y = 0.04 + hop_y + 0.025 * idle_breath

        # Squash & Stretch multipliers!
        sq = math.sin(self.land_squash * math.pi)
        sy_scale = 1.0 + 0.16 * hop_arc - 0.18 * sq + 0.028 * idle_breath
        sxz_scale = 1.0 - 0.08 * hop_arc + 0.13 * sq - 0.014 * idle_breath
        forward_lean = 0.14 * hop_arc  # playful forward tilt mid-jump

        body_accent = lerp_color(accent, ACCENT_ROSE, collision_flash) if collision_flash > 0.0 else accent
        chassis_dark = (42, 38, 68)
        ivory_head = (248, 245, 238)
        eye_col = (140, 248, 255) if collision_flash < 0.2 else (255, 198, 212)

        # Cute periodic blink (120ms every ~3.4s)
        is_blinking = (self.time % 3.4) > 3.28

        def _place_part(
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
            v_loc, f_loc = _box_mesh(
                lx * sxz_scale,
                ly * sy_scale,
                lz * sxz_scale,
                bx * sxz_scale,
                bh * sy_scale,
                bz * sxz_scale,
                top_scale=top_scale,
            )
            if forward_lean > 0.0:
                v_loc[:, 0] += v_loc[:, 1] * forward_lean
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
                ambient=0.46,
                spec_strength=spec,
                emissive=emissive,
                face_colors=face_cols,
            )

        # 1. Hover propulsion base ring
        v_ring, f_ring = _prism_mesh(
            wx, base_y, wz, 0.31 * sxz_scale, 0.26 * sxz_scale, 0.085 * sy_scale, sides=8, phase=yaw + math.pi / 8.0
        )
        self._emit_mesh(
            faces,
            v_ring,
            f_ring,
            base_color=chassis_dark,
            edge_color=body_accent,
            ambient=0.48,
            spec_strength=0.35,
        )

        # 2. Colorful Hero Jacket Torso
        _place_part(
            0.0, 0.085, 0.0, 0.36, 0.27, 0.40,
            col=body_accent,
            edge=lerp_color(body_accent, (255, 255, 255), 0.55),
            top_scale=0.84,
            spec=0.48,
            face_cols={0: ivory_head},
        )

        # 3. Cute side arms / thruster pods
        arm_swing = math.sin(self.hop_phase * math.pi) * 0.04
        for idx_s, side_z in enumerate((-0.24, 0.24)):
            _place_part(
                (-0.01 + arm_swing) if idx_s == 0 else (-0.01 - arm_swing),
                0.12,
                side_z,
                0.22,
                0.15,
                0.09,
                col=lerp_color(body_accent, ivory_head, 0.35),
                edge=body_accent,
                top_scale=0.88,
                spec=0.32,
            )

        # 4. Warm Ivory Rounded Head (+X face is dark visor glass)
        _place_part(
            0.02, 0.355, 0.0, 0.32, 0.24, 0.35,
            col=ivory_head,
            edge=(255, 252, 245),
            top_scale=0.88,
            spec=0.58,
            face_cols={4: (26, 24, 48)},
        )

        # 5. Two Expressive Glowing Eyes on front (+X) face (blink smoothly!)
        eye_h = 0.022 if is_blinking else 0.072
        eye_y = 0.455 if is_blinking else 0.435
        for ez in (-0.075, 0.075):
            _place_part(
                0.184, eye_y, ez, 0.036, eye_h, 0.072,
                col=eye_col,
                edge=(255, 255, 255),
                emissive=0.98,
            )

        # 6. Playful Top Antenna + Glowing Bobble Orb
        _place_part(-0.04, 0.59, 0.0, 0.04, 0.11, 0.04, col=(186, 178, 212), edge=None, spec=0.3)
        orb_pulse = 0.72 + 0.28 * math.sin(self.time * 6.5)
        orb_col = lerp_color(body_accent, (255, 255, 220), 0.45 * orb_pulse)
        _place_part(-0.04, 0.70, 0.0, 0.105, 0.105, 0.105, col=orb_col, edge=(255, 255, 255), emissive=0.98)

    # ------------------------------------------------------------------ Batched Floor & Arrows (Ultra Fast!)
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
        # ONE batched projection for all 36 tiles + centers!
        c_sx, c_sy, c_cz = self.camera.project_points(_TILE_CENTERS_WORLD)
        q_sx, q_sy, q_cz = self.camera.project_points(_TILE_CORNERS_WORLD)
        q_sx_l, q_sy_l, q_cz_l = q_sx.tolist(), q_sy.tolist(), q_cz.tolist()

        order = np.argsort(-c_cz).tolist()
        arrow_specs: List[Tuple[int, int, int]] = []

        for idx in order:
            r = idx // GRID_COLS
            c = idx % GRID_COLS
            pos = (r, c)
            b = idx * 4
            if min(q_cz_l[b], q_cz_l[b + 1], q_cz_l[b + 2], q_cz_l[b + 3]) <= 0.25:
                continue
            poly = [
                (int(q_sx_l[b]), int(q_sy_l[b])),
                (int(q_sx_l[b + 1]), int(q_sy_l[b + 1])),
                (int(q_sx_l[b + 2]), int(q_sy_l[b + 2])),
                (int(q_sx_l[b + 3]), int(q_sy_l[b + 3])),
            ]

            if pos in env.obstacles:
                fill = (58, 52, 88)
                border = (86, 78, 124)
            elif pos == GOAL_POS:
                fill = TILE_GOAL
                border = (146, 252, 212)
            elif show_heatmap and pos in cell_vals:
                norm = (cell_vals[pos] - vmin) / (vmax - vmin + 1e-9)
                fill = heatmap_color(norm)
                border = lerp_color(fill, (255, 250, 240), 0.30)
            elif pos == START_POS:
                fill = TILE_START
                border = (147, 210, 255)
            else:
                # Charming stylized checkerboard sandstone/cream when Heatmap is OFF!
                fill = (232, 222, 198) if ((r + c) % 2 == 0) else (208, 196, 174)
                border = (246, 240, 224)

            is_hovered = self.hovered_cell == pos
            if is_hovered:
                fill = lerp_color(fill, (255, 255, 255), 0.22)
                border = ACCENT_AMBER if edit_obstacles else (255, 255, 255)

            pygame.draw.polygon(surface, fill, poly)
            pygame.draw.polygon(surface, border, poly, width=2 if is_hovered else 1)

            if pos == START_POS:
                wx, wz = _cell_center_xz(float(r), float(c))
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
                    pygame.draw.polygon(surface, (186, 230, 255), [(int(isx[i]), int(isy[i])) for i in range(4)], width=2)

            if show_arrows and pos not in env.obstacles and pos != GOAL_POS and controller != "human":
                sid = GridworldEnv.encode_state(r, c, mask)
                arrow_specs.append((r, c, greedy_action_fn(sid)))

        # ONE batched projection for ALL floor policy arrows!
        if arrow_specs:
            n_arr = len(arrow_specs)
            all_arrows = np.empty((n_arr * 7, 3), dtype=np.float64)
            for k, (r, c, act) in enumerate(arrow_specs):
                wx = c - (GRID_COLS - 1) * 0.5
                wz = r - (GRID_ROWS - 1) * 0.5
                dr, dc = ACTION_DELTAS[act]
                dx, dz = float(dc), float(dr)
                px, pz = -dz, dx
                o = k * 7
                all_arrows[o + 0] = (wx - dx * 0.20 + px * 0.044, 0.018, wz - dz * 0.20 + pz * 0.044)
                all_arrows[o + 1] = (wx + dx * 0.04 + px * 0.044, 0.018, wz + dz * 0.04 + pz * 0.044)
                all_arrows[o + 2] = (wx + dx * 0.04 + px * 0.132, 0.018, wz + dz * 0.04 + pz * 0.132)
                all_arrows[o + 3] = (wx + dx * 0.24,              0.018, wz + dz * 0.24)
                all_arrows[o + 4] = (wx + dx * 0.04 - px * 0.132, 0.018, wz + dz * 0.04 - pz * 0.132)
                all_arrows[o + 5] = (wx + dx * 0.04 - px * 0.044, 0.018, wz + dz * 0.04 - pz * 0.044)
                all_arrows[o + 6] = (wx - dx * 0.20 - px * 0.044, 0.018, wz - dz * 0.20 - pz * 0.044)
            asx, asy, acz = self.camera.project_points(all_arrows)
            asx_l, asy_l, acz_l = asx.tolist(), asy.tolist(), acz.tolist()
            acol = lerp_color(accent, (255, 255, 255), 0.65)
            aedge = lerp_color((28, 22, 54), accent, 0.28)
            for k in range(n_arr):
                o = k * 7
                if acz_l[o] <= 0.25:
                    continue
                apoly = [(int(asx_l[o + j]), int(asy_l[o + j])) for j in range(7)]
                pygame.draw.polygon(surface, acol, apoly)
                pygame.draw.polygon(surface, aedge, apoly, width=1)

    def _draw_trail_3d(
        self,
        surface: pygame.Surface,
        trail: Sequence[Tuple[int, int]],
        accent: Color,
    ) -> None:
        if len(trail) < 2:
            return
        world = np.empty((len(trail), 3), dtype=np.float64)
        for i, (r, c) in enumerate(trail):
            world[i, 0] = c - (GRID_COLS - 1) * 0.5
            world[i, 1] = 0.055
            world[i, 2] = r - (GRID_ROWS - 1) * 0.5
        sx, sy, cz = self.camera.project_points(world)
        if float(np.min(cz)) <= 0.25:
            return
        pts2d = [(int(sx[i]), int(sy[i])) for i in range(len(trail))]
        outer = lerp_color(accent, (30, 22, 58), 0.35)
        core = lerp_color(accent, (255, 255, 255), 0.85)
        pygame.draw.lines(surface, outer, False, pts2d, width=7)
        pygame.draw.lines(surface, accent, False, pts2d, width=4)
        pygame.draw.lines(surface, core, False, pts2d, width=1)
        for p in pts2d[:-1]:
            pygame.draw.circle(surface, accent, p, 5)
            pygame.draw.circle(surface, (255, 255, 255), p, 2)

    def _draw_ripples(self, overlay: pygame.Surface, vp_offset: Tuple[int, int]) -> None:
        ox, oy = vp_offset
        for rip in self.ripples:
            prog = 1.0 - (rip.life / max(1e-6, rip.max_life))
            rad = 0.14 + prog * rip.max_radius
            alpha = int(165 * (1.0 - prog))
            if alpha <= 4:
                continue
            pts = np.empty((_RING_SIDES, 3), dtype=np.float64)
            pts[:, 0] = rip.x + rad * _RING_COS
            pts[:, 1] = 0.022
            pts[:, 2] = rip.z + rad * _RING_SIN
            sx, sy, cz = self.camera.project_points(pts)
            if float(np.min(cz)) <= 0.25:
                continue
            sx_l, sy_l = sx.tolist(), sy.tolist()
            poly = [(int(sx_l[i]) - ox, int(sy_l[i]) - oy) for i in range(_RING_SIDES)]
            pygame.draw.polygon(overlay, (*rip.color, alpha), poly, width=2)

    def _draw_goal_beam(self, overlay: pygame.Surface, vp_offset: Tuple[int, int]) -> None:
        wx, wz = _cell_center_xz(float(GOAL_POS[0]), float(GOAL_POS[1]))
        pulse = 0.78 + 0.22 * math.sin(self.time * 3.8)
        right_xz = np.array([self.camera.right[0], 0.0, self.camera.right[2]], dtype=np.float64)
        rn = float(np.linalg.norm(right_xz))
        if rn < 1e-6:
            return
        right_xz /= rn
        ox, oy = vp_offset
        for rad, height, col, alpha in (
            (0.30, 1.65, (64, 240, 184), int(38 * pulse)),
            (0.15, 1.95, (235, 255, 224), int(58 * pulse)),
        ):
            dx, dz = float(right_xz[0] * rad), float(right_xz[2] * rad)
            quad = np.array(
                [
                    [wx - dx, 0.08, wz - dz],
                    [wx + dx, 0.08, wz + dz],
                    [wx + dx * 0.55, height, wz + dz * 0.55],
                    [wx - dx * 0.55, height, wz - dz * 0.55],
                ],
                dtype=np.float64,
            )
            sx, sy, cz = self.camera.project_points(quad)
            if float(np.min(cz)) <= 0.25:
                continue
            poly = [(int(sx[i]) - ox, int(sy[i]) - oy) for i in range(4)]
            pygame.draw.polygon(overlay, (*col, alpha), poly)

    def _draw_edge_coordinates(self, surface: pygame.Surface) -> None:
        for c in range(GRID_COLS):
            wx, wz = _cell_center_xz(-0.78, float(c))
            p = self.camera.project_point((wx, 0.02, wz))
            if p:
                draw_text(surface, f"c{c}", (p[0], p[1]), size=10, mono=True, color=(226, 214, 238), align="center")
        for r in range(GRID_ROWS):
            wx, wz = _cell_center_xz(float(r), -0.78)
            p = self.camera.project_point((wx, 0.02, wz))
            if p:
                draw_text(surface, f"r{r}", (p[0], p[1]), size=10, mono=True, color=(226, 214, 238), align="center")

    def _draw_floating_labels(
        self,
        surface: pygame.Surface,
        env: GridworldEnv,
        mask: int,
        anim_pos: Sequence[float],
    ) -> None:
        sx, sz = _cell_center_xz(float(START_POS[0]), float(START_POS[1]))
        near_start = abs(float(anim_pos[0]) - START_POS[0]) < 0.45 and abs(float(anim_pos[1]) - START_POS[1]) < 0.45
        s_off = (-0.36, 0.04, -0.36) if near_start else (0.0, 0.14, 0.0)
        ps = self.camera.project_point((sx + s_off[0], s_off[1], sz + s_off[2]))
        if ps:
            draw_pill(surface, "S", (ps[0], ps[1]), (42, 126, 224), size=10, pad_x=6, pad_y=2, align="center")

        c_rew = float(env.collectible_reward)
        for pos, cid in COLLECTIBLES.items():
            collected = bool(mask & (1 << cid))
            wx, wz = _cell_center_xz(float(pos[0]), float(pos[1]))
            if not collected:
                p = self.camera.project_point((wx, 0.90, wz))
                if p:
                    tag = f"C{cid} +{c_rew:g}" if c_rew > 0 else f"C{cid} +0"
                    bg = (196, 114, 18) if c_rew > 0 else (84, 82, 112)
                    draw_pill(surface, tag, (p[0], p[1]), bg, size=10, pad_x=5, pad_y=2, align="center")
            else:
                p = self.camera.project_point((wx, 0.16, wz))
                if p:
                    draw_text(surface, f"C{cid} ok", (p[0], p[1]), size=10, color=(224, 214, 238), align="center")

        gx, gz = _cell_center_xz(float(GOAL_POS[0]), float(GOAL_POS[1]))
        pg = self.camera.project_point((gx, 1.06, gz))
        if pg:
            draw_pill(surface, "GOAL +10", (pg[0], pg[1]), (16, 146, 104), size=10, pad_x=6, pad_y=2, align="center")

        # Floating 3D arcade score popups (+2.0!, GOAL +10!, SLIP!, -0.5)
        for pop in self.popups:
            pp = self.camera.project_point((pop.x, pop.y, pop.z))
            if pp:
                draw_pill(surface, pop.text, (pp[0], pp[1]), pop.bg, fg=pop.color, size=11, pad_x=7, pad_y=3, align="center")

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
        self.camera.bind_viewport(viewport)
        self.hovered_cell = self.camera.pick_cell(mouse_pos[0], mouse_pos[1])

        prev_clip = surface.get_clip()
        surface.set_clip(viewport)
        try:
            self._draw_backdrop(surface, viewport)
            _, _, mask = GridworldEnv.decode_state(state_id)

            # 1) Floating Sky-Island Base
            plinth_faces: List[_Face3D] = []
            self._build_board_plinth(plinth_faces)
            plinth_faces.sort(key=lambda f: f.depth, reverse=True)
            for f in plinth_faces:
                pygame.draw.polygon(surface, f.color, f.pts_2d)
                if f.edge_color:
                    pygame.draw.polygon(surface, f.edge_color, f.pts_2d, width=f.edge_width)

            # 2) Batched 6x6 Floor Tiles + Stylized Heatmap + Policy Arrows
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

            # 3) Contact shadows + floor ripple rings (single reused SRCALPHA overlay)
            vp_size = (viewport.width, viewport.height)
            if self._alpha_surf is None or self._alpha_size != vp_size:
                self._alpha_surf = pygame.Surface(vp_size, pygame.SRCALPHA)
                self._alpha_size = vp_size
            ov = self._alpha_surf
            ov.fill((0, 0, 0, 0))
            vp_off = (viewport.x, viewport.y)

            for pos in env.obstacles:
                wx, wz = _cell_center_xz(float(pos[0]), float(pos[1]))
                self._draw_shadow_disc(ov, vp_off, wx + 0.05, wz - 0.04, 0.45, alpha=95)
            for pos, cid in COLLECTIBLES.items():
                if not (mask & (1 << cid)):
                    wx, wz = _cell_center_xz(float(pos[0]), float(pos[1]))
                    self._draw_shadow_disc(ov, vp_off, wx, wz, 0.24, alpha=78)
            rx, rz = _cell_center_xz(float(anim_pos[0]), float(anim_pos[1]))
            hop_scale = 1.0 - 0.28 * math.sin(self.hop_phase * math.pi)
            self._draw_shadow_disc(ov, vp_off, rx, rz, 0.34 * hop_scale, alpha=118)
            self._draw_shadow_disc(ov, vp_off, rx, rz, 0.40, alpha=56, color=accent)
            if self.ripples:
                self._draw_ripples(ov, vp_off)
            surface.blit(ov, viewport.topleft)

            # 4) Glowing 3-layer 3D path trail
            if show_trail:
                self._draw_trail_3d(surface, trail, accent)

            # 5) All 3D Models (Towers, Golden Crystals, Victory Shrine, Hero Bot)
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

            obj_faces.sort(key=lambda f: f.depth, reverse=True)
            for f in obj_faces:
                pygame.draw.polygon(surface, f.color, f.pts_2d)
                if f.edge_color:
                    pygame.draw.polygon(surface, f.edge_color, f.pts_2d, width=f.edge_width)

            # 6) Goal light beam + warm golden aura halos around active collectibles
            ov.fill((0, 0, 0, 0))
            self._draw_goal_beam(ov, vp_off)
            if c_rew > 0.0:
                pulse = 0.85 + 0.15 * math.sin(self.time * 4.2)
                for pos, cid in COLLECTIBLES.items():
                    if not (mask & (1 << cid)):
                        wx, wz = _cell_center_xz(float(pos[0]), float(pos[1]))
                        bob = 0.44 + 0.085 * math.sin(self.time * 3.6 + cid * 1.7)
                        pc = self.camera.project_point((wx, bob, wz))
                        if pc:
                            gx_p, gy_p = pc[0] - vp_off[0], pc[1] - vp_off[1]
                            pygame.draw.circle(ov, (255, 206, 68, int(26 * pulse)), (gx_p, gy_p), 28)
                            pygame.draw.circle(ov, (255, 236, 138, int(40 * pulse)), (gx_p, gy_p), 16)
            surface.blit(ov, viewport.topleft)

            # 7) 3D Particle bursts (sparks & victory confetti)
            for p in self.particles:
                proj = self.camera.project_point((p.x, p.y, p.z))
                if proj:
                    frac = max(0.0, p.life / max(1e-6, p.max_life))
                    rad = max(1, int(p.size * frac))
                    pygame.draw.circle(surface, p.color, (proj[0], proj[1]), rad)

            # 8) Edge coordinates + floating badges & arcade popups
            self._draw_edge_coordinates(surface)
            self._draw_floating_labels(surface, env, mask, anim_pos)

            # 9) Hover inspector chip
            if self.hovered_cell is not None:
                hr, hc = self.hovered_cell
                if (hr, hc) in env.obstacles:
                    htxt = f"Cell ({hr},{hc}) • TOWER"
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
                    (28, 24, 54),
                    fg=ACCENT_AMBER,
                    size=11,
                    pad_x=9,
                    pad_y=4,
                )

            pygame.draw.rect(surface, (88, 72, 132), viewport, width=1, border_radius=10)
        finally:
            surface.set_clip(prev_clip)
