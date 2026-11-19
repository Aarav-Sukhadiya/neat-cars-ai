"""Look of every window (training view, launcher): colours, fonts and drawing helpers.

One dark palette, one accent per meaning:

* ``ACCENT`` (blue): neutral information, evolved cars
* ``GOOD`` (green) / ``WARN`` (amber) / ``BAD`` (red): status
* ``REF`` (gold): the fixed reference brain
* ``POS`` / ``NEG``: positive / negative weights and activations
"""

import math
from typing import Optional, Sequence

import pygame

from src.render.fonts import get_font

BG = (11, 13, 19)
PANEL = (21, 24, 33)
PANEL_HI = (30, 34, 46)
EDGE = (48, 53, 70)
TEXT = (229, 233, 244)
MUTED = (138, 145, 166)
FAINT = (78, 84, 104)
ACCENT = (86, 156, 255)
GOOD = (72, 214, 138)
WARN = (255, 196, 64)
BAD = (255, 92, 92)
REF = (255, 200, 0)
POS = (64, 200, 170)
NEG = (240, 104, 84)
CAR = (60, 110, 255)

FONT_NAMES = "notosans,dejavusans,liberationsans,segoeui,helvetica,arial"
MONO_NAMES = "notosansmono,dejavusansmono,liberationmono,consolas,monospace"


def font(size: int, bold: bool = False, mono: bool = False) -> pygame.font.Font:
    return get_font(MONO_NAMES if mono else FONT_NAMES, size, bold=bold)


def text(surf: pygame.Surface, s: str, pos, size: int = 16, color=TEXT, anchor: str = "topleft",
         bold: bool = False, mono: bool = False) -> pygame.Rect:
    """Blit ``s`` with its ``anchor`` (any pygame.Rect attribute, e.g. "midright") at ``pos``."""
    img = font(size, bold, mono).render(s, True, color)
    rect = img.get_rect(**{anchor: (int(pos[0]), int(pos[1]))})
    surf.blit(img, rect)
    return rect


def panel(surf: pygame.Surface, rect, title: Optional[str] = None, color=PANEL, radius: int = 10) -> pygame.Rect:
    """A rounded card; returns the content rect (below the title, if any)."""
    rect = pygame.Rect(rect)
    pygame.draw.rect(surf, color, rect, border_radius=radius)
    pygame.draw.rect(surf, EDGE, rect, width=1, border_radius=radius)
    if not title:
        return rect.inflate(-24, -20)
    text(surf, title.upper(), (rect.x + 14, rect.y + 10), 13, MUTED, bold=True)
    return pygame.Rect(rect.x + 12, rect.y + 32, rect.w - 24, rect.h - 42)


def bar(surf: pygame.Surface, rect, frac: float, color, bg=PANEL_HI, radius: int = 4) -> None:
    """Horizontal progress bar, ``frac`` in 0..1."""
    rect = pygame.Rect(rect)
    pygame.draw.rect(surf, bg, rect, border_radius=radius)
    frac = 0.0 if not math.isfinite(frac) else max(0.0, min(1.0, frac))
    if frac > 0:
        pygame.draw.rect(surf, color, (rect.x, rect.y, max(radius * 2, int(rect.w * frac)), rect.h),
                         border_radius=radius)


def signed_bar(surf: pygame.Surface, rect, value: float, bg=PANEL_HI) -> None:
    """Bar centred on zero for a value in -1..1: right in ``POS``, left in ``NEG``."""
    rect = pygame.Rect(rect)
    pygame.draw.rect(surf, bg, rect, border_radius=3)
    mid = rect.x + rect.w // 2
    v = max(-1.0, min(1.0, value if math.isfinite(value) else 0.0))
    w = int(abs(v) * rect.w / 2)
    if w:
        pygame.draw.rect(surf, POS if v > 0 else NEG, (mid if v > 0 else mid - w, rect.y, w, rect.h), border_radius=3)
    pygame.draw.line(surf, FAINT, (mid, rect.y), (mid, rect.bottom - 1))


def sparkline(surf: pygame.Surface, rect, values: Sequence[float], color, label: Optional[str] = None,
              fmt=lambda v: f"{v:,.0f}") -> None:
    """Line chart of ``values`` (one per generation) filling ``rect``, with the last value."""
    rect = pygame.Rect(rect)
    pygame.draw.rect(surf, PANEL_HI, rect, border_radius=6)
    if label:
        text(surf, label, (rect.x + 8, rect.y + 5), 12, MUTED)
    vals = [v for v in values if v is not None and math.isfinite(v)]
    if not vals:
        text(surf, "after the first generation", rect.center, 12, FAINT, "center")
        return
    text(surf, fmt(vals[-1]), (rect.right - 8, rect.y + 4), 13, color, "topright", bold=True)
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    top, bottom = rect.y + 24, rect.bottom - 6
    xs = [rect.x + 8 + (rect.w - 16) * (i / max(1, len(vals) - 1)) for i in range(len(vals))]
    ys = [bottom - (v - lo) / span * (bottom - top) for v in vals]
    pts = list(zip(xs, ys))
    if len(pts) == 1:
        pygame.draw.circle(surf, color, (int(xs[0]), int(ys[0])), 3)
        return
    fill = pygame.Surface(rect.size, pygame.SRCALPHA)
    poly = [(x - rect.x, y - rect.y) for x, y in pts] + [(xs[-1] - rect.x, bottom - rect.y), (xs[0] - rect.x, bottom - rect.y)]
    pygame.draw.polygon(fill, (*color, 40), poly)
    surf.blit(fill, rect.topleft)
    pygame.draw.lines(surf, color, False, pts, 2)
    pygame.draw.circle(surf, color, (int(xs[-1]), int(ys[-1])), 3)


def fmt_num(v: float) -> str:
    """Compact number: 1,234 / 12.3k / 4.5M."""
    if v is None or not math.isfinite(v):
        return "-"
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if a >= 1e4:
        return f"{v / 1e3:.1f}k"
    return f"{v:,.0f}" if a >= 100 else f"{v:,.1f}"


def blend(c1, c2, t: float):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def activation_color(v: float):
    """Node fill for an activation in -1..1: ``NEG`` .. grey .. ``POS``."""
    v = max(-1.0, min(1.0, v if math.isfinite(v) else 0.0))
    return blend(PANEL_HI, POS, v) if v >= 0 else blend(PANEL_HI, NEG, -v)
