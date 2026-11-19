"""Episode observers that show training: a pygame window, or a terminal dashboard.

Both read the run's records from the :class:`~src.render.engine.Engine` they belong to
(generation, previous generation, held-out results, all-time records) and pump the
window's events every frame, so closing the window raises ``UserQuit``.
"""

import os
import sys
import time

import numpy as np
import pygame

from src.ai.episode import EpisodeObserver, Frame
from src.render import theme
from src.render.car import Car
from src.render.hud import Sidebar, TopBar

REFERENCE_COLOR = theme.REF         # the reference (fixed-brain) car: gold
REFERENCE_OUTLINE = (20, 20, 20)
SIM_FPS = 60.0                      # simulated frames per (virtual) second
HEADLESS_PRINT_INTERVAL = 0.066     # seconds between terminal redraws (~15 FPS)
_ANSI_CLEAR = "\033[H\033[2J\033[3J"


def brain_size(genome) -> tuple:
    """``(hidden nodes, enabled connections)`` of a genome."""
    hidden = sum(1 for k in genome.nodes if k >= 4)
    return hidden, sum(1 for c in genome.connections.values() if c.enabled)


def _lead_car(vp):
    """Index of the fittest alive car (first on ties), or None."""
    alive_idx = np.flatnonzero(vp.alive)
    return int(alive_idx[np.argmax(vp.max_fitness[alive_idx])]) if len(alive_idx) else None


def _max_speed(vp) -> float:
    alive_idx = np.flatnonzero(vp.alive)
    return max(0.0, float(vp.speed[alive_idx].max())) if len(alive_idx) else 0.0


class EventPump(EpisodeObserver):
    """Draws nothing; keeps the window responsive."""

    def __init__(self, engine):
        self.engine = engine

    def on_frame(self, frame: Frame) -> None:
        self.engine.handle_events()

    def on_end(self, frame: Frame) -> None:
        self.engine.handle_events()


class ProgressPump(EventPump):
    """For episodes that aren't drawn (the reference car's own run, held-out tests): keeps
    the window responsive and shows a progress box over the last drawn frame."""

    EVERY = 10                      # redraw the box every N frames

    def __init__(self, engine, label: str):
        super().__init__(engine)
        self.label = label

    def on_start(self, car_ai, track) -> None:
        self._draw(0, 1)

    def on_frame(self, frame: Frame) -> None:
        self.engine.handle_events()
        if frame.frame % self.EVERY == 0:
            self._draw(frame.frame, frame.max_frames)

    def _draw(self, done: int, total: int) -> None:
        screen = self.engine.screen
        if screen is None:
            return
        w = 460
        rect = pygame.Rect((self.engine.WIDTH - self.engine.SIDEBAR_WIDTH - w) // 2, 124, w, 64)   # under the banner
        pygame.draw.rect(screen, theme.BG, rect, border_radius=10)
        pygame.draw.rect(screen, theme.EDGE, rect, width=1, border_radius=10)
        theme.text(screen, self.label, (rect.x + 16, rect.y + 10), 15, theme.TEXT, bold=True)
        theme.bar(screen, (rect.x + 16, rect.y + 40, rect.w - 150, 8), done / max(1, total), theme.ACCENT)
        theme.text(screen, f"{done:,} / {total:,} frames", (rect.right - 16, rect.y + 44), 12, theme.MUTED, "midright")
        pygame.display.update(rect)


class TerminalDisplay(EpisodeObserver):
    """Redraws a stats dashboard in the terminal about 15 times a second."""

    def __init__(self, engine):
        self.engine = engine
        self._last_print = 0.0

    def on_frame(self, frame: Frame) -> None:
        self.engine.handle_events()
        now = time.time()
        if now - self._last_print <= HEADLESS_PRINT_INTERVAL:
            return
        self._last_print = now
        sys.stdout.write(self.render(frame))
        sys.stdout.flush()

    def on_end(self, frame: Frame) -> None:
        self.engine.handle_events()
        sys.stdout.write(self.render(frame))       # the final state, however short the episode was
        sys.stdout.flush()

    def render(self, frame: Frame) -> str:
        e, car_ai = self.engine, frame.car_ai
        hidden, conns = brain_size(car_ai.genomes[car_ai.best_index][1]) if car_ai.best_index >= 0 else (0, 0)
        total = len(car_ai.cars)
        bar = "=================================================="
        lines = [
            bar,
            f" NEAT CARS (HEADLESS MODE) - GENERATION {e.generation}",
            bar,
            *([f" Track         : {e.current_episode[2].name} "
               f"({e.current_episode[0] + 1}/{e.current_episode[1]})"]
              if e.current_episode and e.current_episode[1] > 1 else []),
            f" Alive Cars    : {car_ai.remaining_cars} / {total}",
            f" Time Left     : {frame.frames_left / SIM_FPS:.1f}s / {frame.max_frames / SIM_FPS:.1f}s (Virtual)",
            f" Best Fitness  : {car_ai.best_fitness:,.1f}",
            f" Median Fitness: {frame.median_fitness:,.1f}",
            f" Survival Rate : {(car_ai.remaining_cars / total * 100.0):.1f}%",
            f" Live Top Speed: {_max_speed(car_ai.vector_physics) * SIM_FPS:,.1f} px/s",
            f" Brain Size    : {hidden} hidden nodes / {conns} connections",
            bar,
        ]
        m = e.memory
        if e.last_reference:
            lines += [f" REFERENCE CAR ({os.path.basename(e.reference_path)}, Gen {e.last_reference['gen']})", bar]
            lines += [f" {t['name'][:20]:20s}: {t['laps']:5.2f} laps {'survived' if t['survived'] else 'crashed '}"
                      f" | best evolved {t['best_laps']:5.2f} {'survived' if t['best_survived'] else 'crashed'}"
                      for t in e.last_reference["tracks"].values()]
            lines += [bar]
        if m.prev_gen:
            p = m.prev_gen
            lines += [
                f" PREVIOUS GENERATION (Gen {p['gen']})",
                bar,
                f" Best Fitness  : {p['best_fitness']:,.1f}",
                f" Peak Median   : {p['median_fitness']:,.1f}",
                f" Survival Rate : {p['survival_rate']:.1f}%",
                f" Avg Speed     : {p['avg_speed']:,.1f} px/s",
                bar,
            ]
        if e.last_eval:
            from src.render.engine import EVAL_TOP_GENOMES
            lines += [f" HELD-OUT TRACKS (Gen {e.last_eval['gen']}, top {EVAL_TOP_GENOMES} genomes)", bar]
            lines += [f" {res['name'][:20]:20s}: best {res['best_laps']:5.2f} laps, "
                      f"median {res['median_laps']:5.2f}, {res['survival']:5.1f}% survived"
                      for res in e.last_eval["tracks"].values()]
            lines += [bar]
        lines += [
            " ALL-TIME RECORDS (Across Generations)",
            bar,
            f" Highest Fitness      : {m.best_fitness[0]:,.1f} (Gen {m.best_fitness[1]})",
            f" Highest Median Score : {m.best_median[0]:,.1f} (Gen {m.best_median[1]})",
            f" Highest Survival Rate: {m.survival_rate[0]:.1f} % (Gen {m.survival_rate[1]})",
            f" Highest Avg Speed    : {m.avg_speed[0]:,.1f} px/s (Gen {m.avg_speed[1]})",
            bar,
        ]
        if os.name == "nt":
            os.system("cls")
            return "\n".join(lines) + "\n"
        return _ANSI_CLEAR + "\n".join(lines) + "\n"


class WindowDisplay(EpisodeObserver):
    """Track view (top bar, cars, checkpoints, minimap, legend) and the HUD sidebar."""

    def __init__(self, engine):
        self.engine = engine
        self.top_bar = TopBar()
        self.sidebar = Sidebar()

    def on_start(self, car_ai, track) -> None:
        if len(self.engine.train_specs) > 1:
            pygame.display.set_caption(f"{self.engine.title} - {track.name}")

    def on_frame(self, frame: Frame) -> None:
        e, car_ai = self.engine, frame.car_ai
        lead = _lead_car(car_ai.vector_physics)
        reference = frame.companions[0] if frame.companions else None
        if e.follow_reference and reference is not None:
            e.camera.update(reference.cars[0].center)     # F: follow the reference car
        elif lead is not None:
            e.camera.update(car_ai.cars[lead].center)     # follow the fittest alive car
        e.handle_events()
        self.draw(frame, lead)

    def on_end(self, frame: Frame) -> None:
        """Draw the final state with a banner that stays up until the next episode starts
        (NEAT breeds the next generation in between)."""
        e, car_ai = self.engine, frame.car_ai
        e.handle_events()
        secs = frame.frame / SIM_FPS
        if car_ai.remaining_cars == 0:
            what = f"All {len(car_ai.cars):,} cars crashed after {secs:.1f} s"
        else:
            what = f"Time up: {car_ai.remaining_cars:,} of {len(car_ai.cars):,} cars survived"
        episode = e.current_episode
        if episode and episode[0] + 1 < episode[1]:
            nxt = f"next: {e.train_specs[episode[0] + 1].name}"
        else:
            nxt = f"breeding generation {e.generation + 1}"
        self.draw(frame, _lead_car(car_ai.vector_physics), banner=f"{what}  ·  {nxt}")

    def _draw_banner(self, screen, text: str) -> None:
        f = theme.font(16, bold=True)
        w = f.size(text)[0] + 48
        rect = pygame.Rect((self.engine.WIDTH - self.engine.SIDEBAR_WIDTH - w) // 2, 70, w, 42)
        pygame.draw.rect(screen, theme.BG, rect, border_radius=10)
        pygame.draw.rect(screen, theme.WARN, rect, width=2, border_radius=10)
        theme.text(screen, text, rect.center, 16, theme.TEXT, "center", bold=True)

    def _draw_reference(self, screen, cam, ref_ai) -> None:
        """The reference car: gold with a dark outline, gold sensor rays and a "REF" label."""
        car = ref_ai.cars[0]
        if not car.corners:
            car.refresh_corners_positions()
        corners = [cam.apply(c) for c in car.corners]
        center = cam.apply(car.center)
        if car.alive:
            for hit, _ in ref_ai.get_sensors(0):
                pygame.draw.line(screen, REFERENCE_COLOR, center, cam.apply(hit), 1)
        pygame.draw.polygon(screen, REFERENCE_COLOR if car.alive else (140, 110, 0), corners)
        pygame.draw.polygon(screen, REFERENCE_OUTLINE, corners, 3)
        pygame.draw.line(screen, (255, 245, 200), corners[3], corners[0], 4)
        label = theme.font(13, bold=True).render(" REF ", True, REFERENCE_OUTLINE, REFERENCE_COLOR)
        screen.blit(label, (center[0] - label.get_width() // 2, center[1] - Car.CAR_SIZE_Y - label.get_height()))

    def _draw_checkpoints(self, screen, cam, car_ai, lead) -> None:
        """Start line green, the leader's next checkpoint highlighted, the rest faint."""
        cps = car_ai.checkpoints
        if not cps:
            return
        vp = car_ai.vector_physics
        target = int(vp.cp_index[lead]) % len(cps) if lead is not None and vp.has_checkpoints else -1
        view = pygame.Rect(cam.offset_x - 300, cam.offset_y - 300, cam.width + 600, cam.height + 600)
        for i, cp in enumerate(cps):
            if not view.collidepoint(cp[0], cp[1]) and not view.collidepoint(cp[2], cp[3]):
                continue
            p1, p2 = cam.apply((cp[0], cp[1])), cam.apply((cp[2], cp[3]))
            color = theme.GOOD if i == 0 else (theme.WARN if i == target else (150, 120, 60))
            pygame.draw.line(screen, color, p1, p2, 3 if i in (0, target) else 1)
            mid = ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)
            theme.text(screen, str(i), mid, 12, color if i in (0, target) else (190, 160, 100), "center", bold=True)

    def _draw_legend(self, screen, frame: Frame) -> None:
        """Bottom-left: what the colours mean, and the reference car's live stats."""
        e = self.engine
        lines = [(theme.CAR, "Evolved cars (ring: the leading car)"),
                 (theme.POS, "Leading car's sensors"),
                 (theme.WARN, "Its next checkpoint (start line green)")]
        if frame.companions:
            ref = frame.companions[0]
            vp = ref.vector_physics
            n_cp = max(1, len(ref.checkpoints))
            crossed = int(vp.cp_index[0]) if vp.has_checkpoints else 0
            name = os.path.basename(e.reference_path or "reference")
            lines += [(REFERENCE_COLOR, f"REF: fixed brain ({name})"),
                      (None, f"{'ALIVE' if vp.alive[0] else 'CRASHED'} · {crossed / n_cp:.2f} laps · "
                             f"cp {crossed} · {float(vp.speed[0]):.0f} px/f"),
                      (None, f"Press F to follow {'the leading car' if e.follow_reference else 'REF'}")]
        f = theme.font(13)
        width = max(f.size(t)[0] for _, t in lines) + 44
        height = 20 * len(lines) + 14
        rect = pygame.Rect(16, e.HEIGHT - height - 16, width, height)
        box = pygame.Surface(rect.size, pygame.SRCALPHA)
        box.fill((*theme.BG, 215))
        screen.blit(box, rect)
        pygame.draw.rect(screen, theme.EDGE, rect, width=1, border_radius=8)
        for i, (color, t) in enumerate(lines):
            y = rect.y + 8 + 20 * i
            if color:
                pygame.draw.rect(screen, color, (rect.x + 12, y + 3, 12, 12), border_radius=3)
            theme.text(screen, t, (rect.x + 32, y), 13, theme.TEXT if color else theme.MUTED)

    def draw(self, frame: Frame, lead, banner: str = None) -> None:  # pragma: no cover
        e, car_ai = self.engine, frame.car_ai
        screen, cam = e.screen, e.camera
        screen.fill(theme.BG)
        screen.blit(e.track.get_surface(), (-cam.offset_x, -cam.offset_y))
        self._draw_checkpoints(screen, cam, car_ai, lead)

        # Cars (skip those entirely outside the viewport).
        margin = Car.CAR_SIZE_X
        left, top = cam.offset_x - margin, cam.offset_y - margin
        right, bottom = cam.offset_x + cam.width + margin, cam.offset_y + cam.height + margin
        for car in car_ai.cars:
            if car.alive and left <= car.center[0] <= right and top <= car.center[1] <= bottom:
                car.draw(screen, cam)

        for ref_ai in frame.companions:
            self._draw_reference(screen, cam, ref_ai)

        if lead is not None:
            center = cam.apply(car_ai.cars[lead].center)
            for hit, _ in car_ai.get_sensors(lead):
                p = cam.apply(hit)
                pygame.draw.line(screen, theme.POS, center, p, 2)
                pygame.draw.circle(screen, theme.NEG, p, 4)
            pygame.draw.circle(screen, theme.TEXT, center, 22, 2)          # ring around the leader

        track_w = e.WIDTH - e.SIDEBAR_WIDTH
        self.top_bar.draw(screen, (0, 0, track_w, TopBar.HEIGHT), frame, e)
        cam_rect = pygame.Rect(cam.offset_x, cam.offset_y, cam.width, cam.height)
        e.minimap.draw(screen, car_ai.cars, cam_rect, (16, TopBar.HEIGHT + 12),
                       highlights=[(r.cars[0].center, REFERENCE_COLOR) for r in frame.companions])
        self._draw_legend(screen, frame)
        self.sidebar.draw(screen, (track_w, 0, e.SIDEBAR_WIDTH, e.HEIGHT), frame, e, lead)
        if banner:
            self._draw_banner(screen, banner)
        pygame.display.update()
