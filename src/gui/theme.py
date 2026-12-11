"""Modern dark UI theme, font cache, and vector drawing primitives for the Pygame Studio."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import pygame

Color = Tuple[int, int, int]

# Core dark-slate palette
BG_CANVAS: Color = (13, 17, 26)
BG_HEADER: Color = (18, 24, 38)
BG_CARD: Color = (22, 29, 45)
BG_CARD_ALT: Color = (28, 37, 56)
BG_HOVER: Color = (38, 50, 76)
BORDER_SUBTLE: Color = (45, 58, 86)
BORDER_ACTIVE: Color = (99, 102, 241)

TEXT_PRIMARY: Color = (241, 245, 249)
TEXT_SECONDARY: Color = (148, 163, 184)
TEXT_MUTED: Color = (100, 116, 139)

ACCENT_PRIMARY: Color = (99, 102, 241)     # Indigo
ACCENT_CYAN: Color = (56, 189, 248)        # Sky cyan
ACCENT_EMERALD: Color = (16, 185, 129)     # Emerald green
ACCENT_AMBER: Color = (245, 158, 11)       # Warm gold
ACCENT_ROSE: Color = (244, 63, 94)         # Rose red
ACCENT_TEAL: Color = (20, 184, 166)        # Teal

ALGO_COLORS: Dict[str, Color] = {
    "human": ACCENT_AMBER,
    "value_iteration": ACCENT_EMERALD,
    "q_learning": ACCENT_CYAN,
    "reinforce": ACCENT_ROSE,
}

# Gridworld tile colors
TILE_BASE: Color = (29, 38, 58)
TILE_GRID_LINE: Color = (46, 59, 88)
TILE_OBSTACLE: Color = (40, 46, 62)
TILE_CUSTOM_OBS: Color = (78, 42, 52)
TILE_START: Color = (30, 64, 135)
TILE_GOAL: Color = (16, 112, 82)

_FONT_CACHE: Dict[Tuple[int, bool, bool], pygame.font.Font] = {}


def clear_font_cache() -> None:
    """Clear cached Pygame Font objects (must be called on init / before pygame.quit)."""
    _FONT_CACHE.clear()


def get_font(size: int = 15, bold: bool = False, mono: bool = False) -> pygame.font.Font:
    """Return a cached system font with clean fallbacks across Windows/Linux/macOS."""
    if not pygame.font.get_init():
        _FONT_CACHE.clear()
        pygame.font.init()
    key = (int(size), bool(bold), bool(mono))
    if key not in _FONT_CACHE:
        names = (
            "cascadiamono,consolas,dejavusansmono,couriernew"
            if mono
            else "segoeui,inter,arial,dejavusans"
        )
        _FONT_CACHE[key] = pygame.font.SysFont(names, size, bold=bold)
    return _FONT_CACHE[key]


def lerp_color(c1: Color, c2: Color, t: float) -> Color:
    t = max(0.0, min(1.0, float(t)))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def heatmap_color(norm: float) -> Color:
    """Smooth 3-stop colormap (deep navy -> teal -> warm gold) for V/Q overlays."""
    norm = max(0.0, min(1.0, float(norm)))
    low: Color = (26, 42, 76)
    mid: Color = (18, 124, 120)
    high: Color = (212, 165, 38)
    if norm < 0.5:
        return lerp_color(low, mid, norm * 2.0)
    return lerp_color(mid, high, (norm - 0.5) * 2.0)


def draw_card(
    surface: pygame.Surface,
    rect: pygame.Rect,
    fill: Color = BG_CARD,
    border: Optional[Color] = BORDER_SUBTLE,
    radius: int = 12,
    border_width: int = 1,
) -> None:
    pygame.draw.rect(surface, fill, rect, border_radius=radius)
    if border is not None and border_width > 0:
        pygame.draw.rect(surface, border, rect, width=border_width, border_radius=radius)


def draw_text(
    surface: pygame.Surface,
    text: str,
    pos: Tuple[int, int],
    size: int = 15,
    color: Color = TEXT_PRIMARY,
    bold: bool = False,
    mono: bool = False,
    align: str = "topleft",
) -> pygame.Rect:
    font = get_font(size=size, bold=bold, mono=mono)
    rendered = font.render(str(text), True, color)
    rect = rendered.get_rect()
    setattr(rect, align, pos)
    surface.blit(rendered, rect)
    return rect


def draw_pill(
    surface: pygame.Surface,
    text: str,
    pos: Tuple[int, int],
    bg: Color,
    fg: Color = TEXT_PRIMARY,
    size: int = 12,
    pad_x: int = 10,
    pad_y: int = 4,
    align: str = "topleft",
) -> pygame.Rect:
    font = get_font(size=size, bold=True)
    rendered = font.render(str(text), True, fg)
    w = rendered.get_width() + 2 * pad_x
    h = rendered.get_height() + 2 * pad_y
    rect = pygame.Rect(0, 0, w, h)
    setattr(rect, align, pos)
    pygame.draw.rect(surface, bg, rect, border_radius=h // 2)
    surface.blit(rendered, (rect.x + pad_x, rect.y + pad_y))
    return rect


class UIButton:
    """Clickable rounded button tracked per frame for immediate-mode hit testing."""

    def __init__(
        self,
        key: str,
        rect: pygame.Rect,
        label: str,
        active: bool = False,
        accent: Color = ACCENT_PRIMARY,
        enabled: bool = True,
        font_size: int = 13,
    ) -> None:
        self.key = key
        self.rect = rect
        self.label = label
        self.active = active
        self.accent = accent
        self.enabled = enabled
        self.font_size = font_size

    def draw(self, surface: pygame.Surface, mouse_pos: Tuple[int, int]) -> None:
        hovered = self.enabled and self.rect.collidepoint(mouse_pos)
        if not self.enabled:
            bg = (20, 25, 38)
            border = (35, 44, 64)
            fg = TEXT_MUTED
        elif self.active:
            bg = lerp_color(BG_CARD_ALT, self.accent, 0.35 if not hovered else 0.48)
            border = self.accent
            fg = TEXT_PRIMARY
        elif hovered:
            bg = BG_HOVER
            border = lerp_color(BORDER_SUBTLE, self.accent, 0.5)
            fg = TEXT_PRIMARY
        else:
            bg = BG_CARD_ALT
            border = BORDER_SUBTLE
            fg = TEXT_SECONDARY

        pygame.draw.rect(surface, bg, self.rect, border_radius=8)
        pygame.draw.rect(surface, border, self.rect, width=1 if not self.active else 2, border_radius=8)
        draw_text(
            surface,
            self.label,
            self.rect.center,
            size=self.font_size,
            color=fg,
            bold=self.active or hovered,
            align="center",
        )


def draw_vector_arrow(
    surface: pygame.Surface,
    center: Tuple[float, float],
    dr: int,
    dc: int,
    length: float,
    color: Color,
    width: int = 3,
) -> None:
    """Draw a directional policy arrow centered at ``center`` for delta ``(dr, dc)``."""
    cx, cy = center
    dx, dy = float(dc), float(dr)
    start = (cx - dx * length * 0.42, cy - dy * length * 0.42)
    end = (cx + dx * length * 0.48, cy + dy * length * 0.48)
    pygame.draw.line(surface, color, start, end, width=width)

    angle = math.atan2(dy, dx)
    head_len = max(6.0, length * 0.30)
    spread = 0.55
    left = (
        end[0] - head_len * math.cos(angle - spread),
        end[1] - head_len * math.sin(angle - spread),
    )
    right = (
        end[0] - head_len * math.cos(angle + spread),
        end[1] - head_len * math.sin(angle + spread),
    )
    pygame.draw.polygon(surface, color, [end, left, right])


def draw_line_chart(
    surface: pygame.Surface,
    rect: pygame.Rect,
    series: Sequence[Tuple[Sequence[float], Color, str, int]],
    title: str,
    y_label: str = "",
    y_bounds: Optional[Tuple[float, float]] = None,
    log_y: bool = False,
) -> None:
    """Draw a clean vector line chart inside ``rect``."""
    draw_card(surface, rect, fill=BG_CARD_ALT, border=BORDER_SUBTLE, radius=10)
    draw_text(surface, title, (rect.x + 14, rect.y + 10), size=13, bold=True, color=TEXT_PRIMARY)

    plot_rect = pygame.Rect(rect.x + 54, rect.y + 36, rect.width - 70, rect.height - 56)
    if plot_rect.width <= 20 or plot_rect.height <= 20:
        return
    pygame.draw.rect(surface, BG_CANVAS, plot_rect, border_radius=6)
    pygame.draw.rect(surface, BORDER_SUBTLE, plot_rect, width=1, border_radius=6)

    valid_vals: List[float] = []
    max_len = 0
    for vals, _, _, _ in series:
        max_len = max(max_len, len(vals))
        for v in vals:
            if math.isfinite(v) and (not log_y or v > 0):
                valid_vals.append(math.log10(v) if log_y else float(v))

    if not valid_vals or max_len == 0:
        draw_text(
            surface,
            "No training data yet — press Start Training",
            plot_rect.center,
            size=13,
            color=TEXT_MUTED,
            align="center",
        )
        return

    if y_bounds is not None and not log_y:
        y_min, y_max = float(y_bounds[0]), float(y_bounds[1])
    else:
        y_min, y_max = min(valid_vals), max(valid_vals)
        if abs(y_max - y_min) < 1e-9:
            y_min -= 1.0
            y_max += 1.0
        else:
            pad = 0.08 * (y_max - y_min)
            y_min -= pad
            y_max += pad

    # Horizontal grid lines & tick labels
    for i in range(5):
        frac = i / 4.0
        yy = int(plot_rect.bottom - frac * plot_rect.height)
        pygame.draw.line(surface, (28, 36, 54), (plot_rect.left, yy), (plot_rect.right, yy), 1)
        val = y_min + frac * (y_max - y_min)
        label = f"1e{val:.0f}" if log_y else f"{val:.1f}"
        draw_text(surface, label, (plot_rect.left - 6, yy), size=10, color=TEXT_MUTED, mono=True, align="midright")

    draw_text(surface, "1", (plot_rect.left, plot_rect.bottom + 4), size=10, color=TEXT_MUTED, mono=True)
    draw_text(
        surface,
        str(max_len),
        (plot_rect.right, plot_rect.bottom + 4),
        size=10,
        color=TEXT_MUTED,
        mono=True,
        align="topright",
    )
    if y_label:
        draw_text(surface, y_label, (rect.right - 14, rect.y + 12), size=11, color=TEXT_SECONDARY, align="topright")

    # Plot series (downsample to pixel width for crisp rendering)
    legend_x = rect.right - 14
    for vals, color, label, width in series:
        n = len(vals)
        if n == 0:
            continue
        step = max(1, n // max(1, plot_rect.width))
        idxs = list(range(0, n, step))
        if idxs[-1] != n - 1:
            idxs.append(n - 1)
        pts: List[Tuple[int, int]] = []
        for idx in idxs:
            raw = float(vals[idx])
            if not math.isfinite(raw) or (log_y and raw <= 0):
                continue
            yv = math.log10(raw) if log_y else raw
            tx = 0.5 if max_len == 1 else idx / float(max_len - 1)
            ty = (yv - y_min) / (y_max - y_min)
            ty = max(0.0, min(1.0, ty))
            px = int(plot_rect.left + tx * (plot_rect.width - 1))
            py = int(plot_rect.bottom - 1 - ty * (plot_rect.height - 2))
            pts.append((px, py))
        if len(pts) >= 2:
            pygame.draw.lines(surface, color, False, pts, width=width)
        elif len(pts) == 1:
            pygame.draw.circle(surface, color, pts[0], 3)

        if label:
            r = draw_text(surface, label, (legend_x, rect.y + 12), size=11, color=color, bold=True, align="topright")
            legend_x = r.left - 14
