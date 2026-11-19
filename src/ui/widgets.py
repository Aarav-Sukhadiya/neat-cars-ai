"""Small pygame widgets for the launcher, drawn with :mod:`src.render.theme`.

Each widget has a ``rect``, ``handle(event, ui) -> bool`` (True if it used the event) and
``draw(surf, ui)``. ``ui`` is the shared :class:`UI` state: which widget has keyboard
focus, where the mouse is, and the clock for the text cursor.
"""

import time
from typing import Callable, List, Optional

import pygame

from src.render import theme


class UI:
    def __init__(self):
        self.focus: Optional["TextInput"] = None
        self.mouse = (0, 0)

    def set_focus(self, widget) -> None:
        if self.focus is not None and self.focus is not widget:
            self.focus.commit()
        self.focus = widget


def _clicked(event, rect) -> bool:
    return event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and rect.collidepoint(event.pos)


class Widget:
    def __init__(self, rect):
        self.rect = pygame.Rect(rect)
        self.enabled = True
        self.visible = True

    def handle(self, event, ui: UI) -> bool:
        return False

    def draw(self, surf, ui: UI) -> None:
        pass


class Button(Widget):
    KINDS = {"primary": (theme.ACCENT, (12, 16, 24)), "good": (theme.GOOD, (10, 24, 16)),
             "danger": (theme.BAD, (30, 10, 10)), "secondary": (theme.PANEL_HI, theme.TEXT)}

    def __init__(self, rect, label: str, on_click: Callable[[], None], kind: str = "secondary", tooltip: str = ""):
        super().__init__(rect)
        self.label, self.on_click, self.kind, self.tooltip = label, on_click, kind, tooltip

    def handle(self, event, ui):
        if self.visible and self.enabled and _clicked(event, self.rect):
            self.on_click()
            return True
        return False

    def draw(self, surf, ui):
        if not self.visible:
            return
        bg, fg = self.KINDS[self.kind]
        if not self.enabled:
            bg, fg = theme.PANEL, theme.FAINT
        elif self.rect.collidepoint(ui.mouse):
            bg = theme.blend(bg, (255, 255, 255), 0.12)
        pygame.draw.rect(surf, bg, self.rect, border_radius=8)
        if self.kind == "secondary":
            pygame.draw.rect(surf, theme.EDGE, self.rect, width=1, border_radius=8)
        theme.text(surf, self.label, self.rect.center, 14, fg, "center", bold=self.kind != "secondary")


class Toggle(Widget):
    def __init__(self, rect, label: str, value: bool, on_change: Callable[[bool], None] = None, hint: str = ""):
        super().__init__(rect)
        self.label, self.value, self.on_change, self.hint = label, value, on_change, hint

    def handle(self, event, ui):
        if self.visible and self.enabled and _clicked(event, self.rect):
            self.value = not self.value
            if self.on_change:
                self.on_change(self.value)
            return True
        return False

    def draw(self, surf, ui):
        if not self.visible:
            return
        knob = pygame.Rect(self.rect.x, self.rect.centery - 11, 40, 22)
        on = self.value and self.enabled
        pygame.draw.rect(surf, theme.ACCENT if on else theme.PANEL_HI, knob, border_radius=11)
        pygame.draw.rect(surf, theme.EDGE, knob, width=1, border_radius=11)
        pygame.draw.circle(surf, theme.TEXT if self.enabled else theme.FAINT,
                           (knob.right - 11 if self.value else knob.x + 11, knob.centery), 8)
        color = theme.TEXT if self.enabled else theme.FAINT
        theme.text(surf, self.label, (knob.right + 12, self.rect.centery - (7 if self.hint else 0)), 14, color, "midleft")
        if self.hint:
            theme.text(surf, self.hint, (knob.right + 12, self.rect.centery + 10), 11, theme.MUTED, "midleft")


class TextInput(Widget):
    """A one-line text field. Typing goes to the focused field; Enter/Tab or clicking
    elsewhere commits (``on_change(text)``), Escape reverts."""

    def __init__(self, rect, label: str, text: str = "", on_change: Callable[[str], None] = None,
                 placeholder: str = "", allowed: Optional[str] = None, mono: bool = False):
        super().__init__(rect)
        self.label, self.text, self.on_change = label, text, on_change
        self.placeholder, self.allowed, self.mono = placeholder, allowed, mono
        self._saved = text

    @property
    def box(self) -> pygame.Rect:
        return pygame.Rect(self.rect.x, self.rect.y + (18 if self.label else 0), self.rect.w,
                           self.rect.h - (18 if self.label else 0))

    def set(self, text: str) -> None:
        self.text = self._saved = text

    def commit(self) -> None:
        if self.text != self._saved:
            self._saved = self.text
            if self.on_change:
                self.on_change(self.text)

    def handle(self, event, ui):
        if not (self.visible and self.enabled):
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.box.collidepoint(event.pos):
                ui.set_focus(self)
                return True
            if ui.focus is self:
                ui.set_focus(None)
            return False
        if ui.focus is not self:
            return False
        if event.type == pygame.TEXTINPUT:
            chars = event.text if self.allowed is None else "".join(c for c in event.text if c in self.allowed)
            self.text += chars
            return True
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_BACKSPACE:
                self.text = self.text[:-1]
            elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_TAB):
                ui.set_focus(None)
            elif event.key == pygame.K_ESCAPE:
                self.text = self._saved
                ui.focus = None
            return True
        return False

    def draw(self, surf, ui):
        if not self.visible:
            return
        if self.label:
            theme.text(surf, self.label.upper(), (self.rect.x, self.rect.y), 11, theme.MUTED, bold=True)
        box, focused = self.box, ui.focus is self
        pygame.draw.rect(surf, theme.PANEL_HI if self.enabled else theme.PANEL, box, border_radius=6)
        pygame.draw.rect(surf, theme.ACCENT if focused else theme.EDGE, box, width=2 if focused else 1, border_radius=6)
        shown = self.text if (self.text or focused) else self.placeholder
        color = theme.TEXT if self.text else theme.FAINT
        clip = surf.get_clip()
        surf.set_clip(box.inflate(-12, 0))
        img = theme.font(14, mono=self.mono).render(shown, True, color if self.enabled else theme.FAINT)
        x = box.x + 8 if img.get_width() < box.w - 20 else box.right - 12 - img.get_width()
        surf.blit(img, (x, box.centery - img.get_height() // 2))
        if focused and int(time.time() * 2) % 2 == 0:
            cx = x + (img.get_width() if self.text else 0) + 1
            pygame.draw.line(surf, theme.TEXT, (cx, box.y + 7), (cx, box.bottom - 7), 2)
        surf.set_clip(clip)


class Stepper(Widget):
    """A number with - / + buttons; click the number to type one; the wheel also steps."""

    def __init__(self, rect, label: str, value: float, step: float, lo: float, hi: float,
                 on_change: Callable[[float], None] = None, integer: bool = True, fmt=None, hint: str = ""):
        super().__init__(rect)
        self.label, self.value, self.step, self.lo, self.hi = label, value, step, lo, hi
        self.on_change, self.integer, self.hint = on_change, integer, hint
        self.fmt = fmt or ((lambda v: f"{int(v):,}") if integer else (lambda v: f"{v:g}"))
        top = self.rect.y + 18
        h = self.rect.h - 18
        self.minus = pygame.Rect(self.rect.x, top, h, h)
        self.plus = pygame.Rect(self.rect.right - h, top, h, h)
        self.field = TextInput((self.minus.right + 4, top, self.plus.x - self.minus.right - 8, h), "",
                               self.fmt(value), self._typed, allowed="0123456789." if not integer else "0123456789")

    def set(self, value) -> None:
        self.value = value
        self.field.set(self.fmt(value))

    def _apply(self, value) -> None:
        value = max(self.lo, min(self.hi, value))
        if self.integer:
            value = int(round(value))
        self.set(value)
        if self.on_change:
            self.on_change(value)

    def _typed(self, text: str) -> None:
        try:
            self._apply(float(text.replace(",", "")))
        except ValueError:
            self.set(self.value)

    def handle(self, event, ui):
        if not (self.visible and self.enabled):
            return False
        if _clicked(event, self.minus):
            self._apply(self.value - self.step)
            return True
        if _clicked(event, self.plus):
            self._apply(self.value + self.step)
            return True
        if event.type == pygame.MOUSEWHEEL and self.rect.collidepoint(ui.mouse):
            self._apply(self.value + self.step * (1 if event.y > 0 else -1))
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.field.box.collidepoint(event.pos):
            self.field.text = ""                      # start typing a fresh number
        return self.field.handle(event, ui)

    def draw(self, surf, ui):
        if not self.visible:
            return
        color = theme.MUTED if self.enabled else theme.FAINT
        theme.text(surf, self.label.upper(), (self.rect.x, self.rect.y), 11, color, bold=True)
        if self.hint:
            theme.text(surf, self.hint, (self.rect.right, self.rect.y), 11, theme.FAINT, "topright")
        self.field.enabled = self.enabled
        if ui.focus is not self.field:
            self.field.text = self.fmt(self.value)
        self.field.draw(surf, ui)
        for r, sign in ((self.minus, "−"), (self.plus, "+")):
            hover = self.enabled and r.collidepoint(ui.mouse)
            pygame.draw.rect(surf, theme.blend(theme.PANEL_HI, (255, 255, 255), 0.1 if hover else 0), r, border_radius=6)
            pygame.draw.rect(surf, theme.EDGE, r, width=1, border_radius=6)
            theme.text(surf, sign, r.center, 18, theme.TEXT if self.enabled else theme.FAINT, "center", bold=True)


class Choice(Widget):
    """Pick one of ``options`` (labels): click (or the arrows) to cycle forwards / backwards."""

    def __init__(self, rect, label: str, options: List[str], index: int = 0,
                 on_change: Callable[[int], None] = None):
        super().__init__(rect)
        self.label, self.options, self.index, self.on_change = label, list(options), index, on_change

    @property
    def box(self) -> pygame.Rect:
        return pygame.Rect(self.rect.x, self.rect.y + 18, self.rect.w, self.rect.h - 18)

    def set_options(self, options: List[str], index: int = 0) -> None:
        self.options, self.index = list(options), max(0, min(index, len(options) - 1))

    def _move(self, d: int) -> None:
        if self.options:
            self.index = (self.index + d) % len(self.options)
            if self.on_change:
                self.on_change(self.index)

    def handle(self, event, ui):
        if not (self.visible and self.enabled) or not self.options:
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and self.box.collidepoint(event.pos) and event.button in (1, 3):
            left_arrow = event.pos[0] < self.box.x + 30
            self._move(-1 if (event.button == 3 or left_arrow) else 1)
            return True
        if event.type == pygame.MOUSEWHEEL and self.box.collidepoint(ui.mouse):
            self._move(-1 if event.y > 0 else 1)
            return True
        return False

    def draw(self, surf, ui):
        if not self.visible:
            return
        theme.text(surf, self.label.upper(), (self.rect.x, self.rect.y), 11, theme.MUTED, bold=True)
        box = self.box
        hover = self.enabled and box.collidepoint(ui.mouse)
        pygame.draw.rect(surf, theme.blend(theme.PANEL_HI, (255, 255, 255), 0.06 if hover else 0), box, border_radius=6)
        pygame.draw.rect(surf, theme.EDGE, box, width=1, border_radius=6)
        theme.text(surf, "‹", (box.x + 14, box.centery), 20, theme.MUTED, "center")
        theme.text(surf, "›", (box.right - 14, box.centery), 20, theme.MUTED, "center")
        label = self.options[self.index] if self.options else "-"
        clip = surf.get_clip()
        surf.set_clip(box.inflate(-56, 0))
        theme.text(surf, label, box.center, 14, theme.TEXT if self.enabled else theme.FAINT, "center")
        surf.set_clip(clip)
