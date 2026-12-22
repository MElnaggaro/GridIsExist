"""Modern dark UI theme, font cache, and vector drawing primitives for the Pygame Studio."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import pygame

Color = Tuple[int, int, int]

# Vibrant "Twilight Sky-Island" stylized game palette (warm, joyful & cohesive)
BG_CANVAS: Color = (18, 16, 36)            # Warm deep twilight plum
BG_HEADER: Color = (25, 22, 48)            # Elevated indigo-plum bar
BG_CARD: Color = (30, 26, 56)              # Soft twilight card surface
BG_CARD_ALT: Color = (39, 34, 72)          # Nested control surface
BG_HOVER: Color = (54, 48, 96)             # Crisp interactive hover
BORDER_SUBTLE: Color = (62, 55, 108)       # Warm lavender-slate outline
BORDER_ACTIVE: Color = (167, 139, 250)     # Soft luminous violet

TEXT_PRIMARY: Color = (252, 249, 245)      # Warm pearl white
TEXT_SECONDARY: Color = (196, 189, 222)    # Soft pastel lavender
TEXT_MUTED: Color = (138, 130, 172)        # Muted twilight lavender

ACCENT_PRIMARY: Color = (152, 114, 255)    # Playful Royal Violet
ACCENT_CYAN: Color = (56, 198, 255)        # Bright Sky Blue
ACCENT_EMERALD: Color = (46, 213, 152)     # Lush Meadow Emerald
ACCENT_AMBER: Color = (255, 196, 54)       # Sunny Arcade Gold
ACCENT_ROSE: Color = (255, 102, 146)       # Vibrant Coral-Pink
ACCENT_TEAL: Color = (48, 213, 200)        # Tropical Aqua

ALGO_COLORS: Dict[str, Color] = {
    "human": ACCENT_AMBER,
    "value_iteration": ACCENT_EMERALD,
    "q_learning": ACCENT_CYAN,
    "reinforce": ACCENT_ROSE,
}

# Stylized warm game board tile colors
TILE_BASE: Color = (64, 58, 104)
TILE_GRID_LINE: Color = (94, 86, 146)
TILE_OBSTACLE: Color = (72, 58, 86)
TILE_CUSTOM_OBS: Color = (138, 56, 146)
TILE_START: Color = (46, 134, 222)
TILE_GOAL: Color = (28, 168, 122)

_FONT_CACHE: Dict[Tuple[int, bool, bool], pygame.font.Font] = {}
_TEXT_CACHE: Dict[Tuple[str, int, bool, bool, Color], pygame.Surface] = {}
_TEXT_CACHE_LIMIT = 512


def clear_font_cache() -> None:
    """Clear cached Pygame Font and text surfaces (must be called on init / before pygame.quit)."""
    _FONT_CACHE.clear()
    _TEXT_CACHE.clear()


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
    """Playful vibrant game colormap (soft twilight blue -> lagoon aqua -> meadow mint -> warm sunlit cream-gold)."""
    norm = max(0.0, min(1.0, float(norm)))
    s0: Color = (72, 84, 154)     # Soft Twilight Periwinkle
    s1: Color = (56, 148, 196)    # Bright Lagoon Sky
    s2: Color = (58, 196, 168)    # Fresh Meadow Mint
    s3: Color = (255, 214, 102)   # Warm Sunlit Honey-Gold
    if norm < 0.35:
        return lerp_color(s0, s1, norm / 0.35)
    if norm < 0.72:
        return lerp_color(s1, s2, (norm - 0.35) / 0.37)
    return lerp_color(s2, s3, (norm - 0.72) / 0.28)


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
        # Subtle top specular edge sheen for tactile layered card depth
        if rect.width > radius * 2 + 6 and rect.height >= 28:
            sheen = lerp_color(border, (226, 236, 255), 0.22)
            pygame.draw.line(
                surface,
                sheen,
                (rect.x + radius, rect.y + 1),
                (rect.right - radius, rect.y + 1),
                1,
            )


def _render_cached_text(
    text: str,
    size: int,
    color: Color,
    bold: bool,
    mono: bool,
) -> pygame.Surface:
    key = (text, int(size), bool(bold), bool(mono), color)
    surf = _TEXT_CACHE.get(key)
    if surf is None:
        if len(_TEXT_CACHE) >= _TEXT_CACHE_LIMIT:
            _TEXT_CACHE.clear()
        font = get_font(size=size, bold=bold, mono=mono)
        surf = font.render(text, True, color)
        _TEXT_CACHE[key] = surf
    return surf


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
    rendered = _render_cached_text(str(text), size, color, bold, mono)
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
    rendered = _render_cached_text(str(text), size, fg, True, False)
    w = rendered.get_width() + 2 * pad_x
    h = rendered.get_height() + 2 * pad_y
    rect = pygame.Rect(0, 0, w, h)
    setattr(rect, align, pos)
    pygame.draw.rect(surface, bg, rect, border_radius=h // 2)
    rim = lerp_color(bg, (255, 255, 255), 0.25)
    pygame.draw.rect(surface, rim, rect, width=1, border_radius=h // 2)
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
            bg = (22, 19, 42)
            border = (42, 37, 74)
            fg = TEXT_MUTED
        elif self.active:
            bg = lerp_color(BG_CARD_ALT, self.accent, 0.38 if not hovered else 0.50)
            border = lerp_color(self.accent, (255, 255, 255), 0.18 if hovered else 0.04)
            fg = TEXT_PRIMARY
        elif hovered:
            bg = lerp_color(BG_HOVER, self.accent, 0.16)
            border = lerp_color(BORDER_SUBTLE, self.accent, 0.62)
            fg = TEXT_PRIMARY
        else:
            bg = BG_CARD_ALT
            border = BORDER_SUBTLE
            fg = TEXT_SECONDARY

        pygame.draw.rect(surface, bg, self.rect, border_radius=9)
        if self.active and self.rect.width > 18:
            sheen = lerp_color(self.accent, (255, 255, 255), 0.48)
            pygame.draw.line(
                surface,
                sheen,
                (self.rect.x + 9, self.rect.y + 1),
                (self.rect.right - 9, self.rect.y + 1),
                1,
            )
        pygame.draw.rect(surface, border, self.rect, width=1 if not self.active else 2, border_radius=9)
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
