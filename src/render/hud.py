"""The training window's heads-up display: top bar, sidebar, legend.

Sidebar (right), top to bottom:

* generation and run name;
* the best car's brain (:class:`~src.render.brain_view.NetworkView`), live;
* six stat cards: cars alive, time left, best and median fitness, top speed, best car's laps;
* history: best fitness and survival per finished generation, all-time records, and
  the latest held-out / reference-car results when those options are on.
"""

import os

import numpy as np
import pygame

from src.render import theme
from src.render.brain_view import NetworkView

SIM_FPS = 60.0


def _laps(car_ai, i) -> float:
    vp = car_ai.vector_physics
    if i is None or i < 0 or not vp.has_checkpoints:
        return 0.0
    return float(vp.cp_index[i]) / max(1, len(car_ai.checkpoints))


class TopBar:
    HEIGHT = 46

    def draw(self, screen, rect, frame, engine) -> None:
        rect = pygame.Rect(rect)
        bg = pygame.Surface(rect.size, pygame.SRCALPHA)
        bg.fill((*theme.BG, 225))
        screen.blit(bg, rect)
        pygame.draw.line(screen, theme.EDGE, rect.bottomleft, rect.bottomright)
        car_ai, cy = frame.car_ai, rect.centery

        name = frame.track.name
        if engine.current_episode and engine.current_episode[1] > 1:
            name += f"   ({engine.current_episode[0] + 1}/{engine.current_episode[1]})"
        theme.text(screen, "TRACK", (rect.x + 16, cy), 12, theme.MUTED, "midleft", bold=True)
        theme.text(screen, name, (rect.x + 70, cy), 17, theme.TEXT, "midleft", bold=True)

        # Time left (middle) and cars alive (right), each as a labelled bar.
        bw = max(120, min(260, rect.w // 5))
        tx = rect.centerx - bw // 2 + 40
        theme.text(screen, "TIME", (tx - 10, cy), 12, theme.MUTED, "midright", bold=True)
        theme.bar(screen, (tx, cy - 4, bw, 8), frame.frames_left / max(1, frame.max_frames), theme.WARN)
        theme.text(screen, f"{frame.frames_left / SIM_FPS:4.1f}s", (tx + bw + 8, cy), 14, theme.TEXT, "midleft")

        total = len(car_ai.cars)
        ax = rect.right - bw - 92
        theme.text(screen, "ALIVE", (ax - 10, cy), 12, theme.MUTED, "midright", bold=True)
        theme.bar(screen, (ax, cy - 4, bw, 8), car_ai.remaining_cars / max(1, total), theme.GOOD)
        theme.text(screen, f"{car_ai.remaining_cars}/{total}", (ax + bw + 8, cy), 14, theme.TEXT, "midleft")


class Sidebar:
    def __init__(self):
        self.brain = NetworkView()

    def draw(self, screen, rect, frame, engine, lead=None) -> None:
        """``lead``: index of the car the camera follows (its brain is shown); None when no
        car is driving any more (then the fittest car's brain is shown)."""
        r = pygame.Rect(rect)
        pygame.draw.rect(screen, theme.BG, r)
        pygame.draw.line(screen, theme.EDGE, r.topleft, r.bottomleft, 2)
        car_ai = frame.car_ai
        pad = 14
        x, w = r.x + pad, r.w - 2 * pad
        y = r.y + 12

        # Header: generation, run.
        theme.text(screen, "GENERATION", (x, y), 12, theme.MUTED, bold=True)
        theme.text(screen, str(engine.generation), (x, y + 14), 34, theme.TEXT, bold=True)
        theme.text(screen, engine.run_key[:34], (r.right - pad, y + 2), 13, theme.MUTED, "topright")
        theme.text(screen, f"{len(car_ai.cars)} cars", (r.right - pad, y + 22), 13, theme.MUTED, "topright")
        y += 62

        # The followed (leading) car's brain; the fittest car's once every car has stopped.
        h_brain = max(220, min(380, int(r.h * 0.36)))
        brain_rect = pygame.Rect(x, y, w, h_brain)
        shown = lead if lead is not None else (car_ai.best_index if car_ai.best_index >= 0 else None)
        title = "Leading car's brain" if lead is not None else "Best car's brain"
        content = theme.panel(screen, brain_rect, title)
        if shown is not None:
            alive = bool(car_ai.vector_physics.alive[shown])
            self.brain.set_brain(car_ai.genomes[shown][1], car_ai.config, content)
            self.brain.update(car_ai._inputs_buf[shown], car_ai.brain.input_scale)
            self.brain.draw(screen, alive)
            chip = "DRIVING" if alive else "CRASHED"
            theme.text(screen, chip, (brain_rect.right - 12, brain_rect.y + 10), 12,
                       theme.GOOD if alive else theme.BAD, "topright", bold=True)
            theme.text(screen, self.brain.stats(), (brain_rect.right - 12, brain_rect.bottom - 8), 11,
                       theme.FAINT, "bottomright")
        else:
            theme.text(screen, "waiting for the first car to score", content.center, 13, theme.FAINT, "center")
        y += h_brain + 10

        # Stat cards (2 x 3).
        vp = car_ai.vector_physics
        total = max(1, len(car_ai.cars))
        alive_idx = np.flatnonzero(vp.alive)
        top_speed = float(vp.speed[alive_idx].max()) * SIM_FPS if len(alive_idx) else 0.0
        cards = [
            ("Cars alive", f"{car_ai.remaining_cars} / {len(car_ai.cars)}", car_ai.remaining_cars / total, theme.GOOD),
            ("Time left", f"{frame.frames_left / SIM_FPS:.1f} s", frame.frames_left / max(1, frame.max_frames), theme.WARN),
            ("Best fitness", theme.fmt_num(car_ai.best_fitness), None, theme.ACCENT),
            ("Median fitness", theme.fmt_num(frame.median_fitness), None, theme.ACCENT),
            ("Top speed", f"{top_speed:,.0f} px/s", None, theme.NEG),
            ("Leading car", f"{_laps(car_ai, shown):.2f} laps", None, theme.POS),
        ]
        cw, ch = (w - 10) // 2, 58
        for i, (label, value, frac, color) in enumerate(cards):
            cx, cy = x + (i % 2) * (cw + 10), y + (i // 2) * (ch + 8)
            pygame.draw.rect(screen, theme.PANEL, (cx, cy, cw, ch), border_radius=8)
            pygame.draw.rect(screen, theme.EDGE, (cx, cy, cw, ch), width=1, border_radius=8)
            theme.text(screen, label.upper(), (cx + 10, cy + 7), 11, theme.MUTED, bold=True)
            theme.text(screen, value, (cx + 10, cy + 22), 19, color if frac is None else theme.TEXT, bold=True)
            if frac is not None:
                theme.bar(screen, (cx + 10, cy + ch - 10, cw - 20, 4), frac, color)
        y += 3 * (ch + 8) + 2

        # History of finished generations.
        h_hist = r.bottom - y - 12
        if h_hist < 90:
            return
        content = theme.panel(screen, (x, y, w, h_hist), "History")
        hist = engine.memory.history
        lines = self._extra_lines(engine)
        spark_h = max(48, min(78, (content.h - 26 - 18 * len(lines) - 8) // 2))
        theme.sparkline(screen, (content.x, content.y, content.w, spark_h), [g["top_fitness"] for g in hist],
                        theme.ACCENT, "Best fitness per generation", theme.fmt_num)
        theme.sparkline(screen, (content.x, content.y + spark_h + 6, content.w, spark_h),
                        [g["survival_rate"] for g in hist], theme.GOOD, "Survival per generation",
                        lambda v: f"{v:.1f}%")
        ly = content.y + 2 * spark_h + 14
        m = engine.memory
        theme.text(screen, f"Records:  fitness {theme.fmt_num(m.best_fitness[0])} (gen {m.best_fitness[1]})   "
                           f"survival {m.survival_rate[0]:.1f}% (gen {m.survival_rate[1]})",
                   (content.x, ly), 12, theme.MUTED)
        for i, (color, line) in enumerate(lines):
            theme.text(screen, line, (content.x, ly + 18 * (i + 1)), 12, color)

        # Recent generations, newest first, in whatever space is left.
        ty = ly + 18 * (len(lines) + 1) + 10
        rows = (content.bottom - ty - 18) // 17
        if rows >= 2 and hist:
            cols = [("GEN", 0), ("BEST FITNESS", 0.16), ("SURVIVED", 0.48), ("AVG SPEED", 0.72)]
            for name, fx in cols:
                theme.text(screen, name, (content.x + content.w * fx, ty), 11, theme.FAINT, bold=True)
            for i, g in enumerate(reversed(hist[-rows:])):
                yy = ty + 17 * (i + 1)
                vals = [str(g["gen"]), theme.fmt_num(g["top_fitness"]), f"{g['survival_rate']:.1f}%",
                        f"{g['avg_speed']:,.0f} px/s"]
                for (_, fx), v in zip(cols, vals):
                    theme.text(screen, v, (content.x + content.w * fx, yy), 12, theme.TEXT if i == 0 else theme.MUTED)

    @staticmethod
    def _extra_lines(engine):
        """Latest held-out and reference-car results, one short line per track."""
        lines = []
        if engine.last_eval:
            for res in engine.last_eval["tracks"].values():
                lines.append((theme.ACCENT, f"Held-out {res['name'][:16]}: {res['best_laps']:.2f} laps, "
                                            f"{res['survival']:.0f}% survived"))
        if engine.last_reference:
            name = os.path.basename(engine.reference_path or "")
            for t in engine.last_reference["tracks"].values():
                lines.append((theme.REF, f"REF ({name}) {t['name'][:14]}: {t['laps']:.2f} laps"
                                         f"{'' if t['survived'] else ' (crashed)'}"))
        return lines[:4]
