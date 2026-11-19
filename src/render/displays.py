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
from src.render.car import Car
from src.render.colors import Color
from src.render.fonts import get_font
from src.render.neural_network.nn import NN

REFERENCE_COLOR = (255, 200, 0)     # the reference (fixed-brain) car: gold
REFERENCE_OUTLINE = (20, 20, 20)
SIM_FPS = 60.0                      # simulated frames per (virtual) second
HEADLESS_PRINT_INTERVAL = 0.066     # seconds between terminal redraws (~15 FPS)
_ANSI_CLEAR = "\033[H\033[2J\033[3J"


class _BestBrain:
    """Network view of the episode's fittest car, built only when the lead changes
    (building one is expensive for big populations)."""

    def __init__(self, position):
        self.position = position
        self._key = None
        self.nn = None

    def update(self, car_ai):
        if car_ai.best_index < 0:
            return None
        key = (id(car_ai), car_ai.best_index)
        if key != self._key:
            _, genome = car_ai.genomes[car_ai.best_index]
            self.nn = NN(car_ai.config, genome, self.position)
            self._key = key
        for node in self.nn.nodes:
            node.inputs = car_ai.best_inputs
            node.output = car_ai.best_choice
        return self.nn


def _lead_car(vp):
    """Index of the fittest alive car (first on ties), or None."""
    alive_idx = np.flatnonzero(vp.alive)
    return int(alive_idx[np.argmax(vp.max_fitness[alive_idx])]) if len(alive_idx) else None


def _max_speed(vp) -> float:
    alive_idx = np.flatnonzero(vp.alive)
    return max(0.0, float(vp.speed[alive_idx].max())) if len(alive_idx) else 0.0


class EventPump(EpisodeObserver):
    """Draws nothing; keeps the window responsive (held-out evaluation in GUI mode)."""

    def __init__(self, engine):
        self.engine = engine

    def on_frame(self, frame: Frame) -> None:
        self.engine.handle_events()


class TerminalDisplay(EpisodeObserver):
    """Redraws a stats dashboard in the terminal about 15 times a second."""

    def __init__(self, engine):
        self.engine = engine
        self.brain = _BestBrain((0, 0))
        self._last_print = 0.0

    def on_frame(self, frame: Frame) -> None:
        self.engine.handle_events()
        now = time.time()
        if now - self._last_print <= HEADLESS_PRINT_INTERVAL:
            return
        self._last_print = now
        sys.stdout.write(self.render(frame))
        sys.stdout.flush()

    def render(self, frame: Frame) -> str:
        e, car_ai = self.engine, frame.car_ai
        nn = self.brain.update(car_ai)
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
            f" Brain Size    : {len(nn.nodes) if nn else 0} Nodes / {len(nn.connections) if nn else 0} Conns",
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
    """Draws the track, cars, minimap, stats sidebar and the leader's network."""

    def __init__(self, engine):
        self.engine = engine
        self.brain = _BestBrain((engine.WIDTH - engine.SIDEBAR_WIDTH + 30, 270))
        self.checkpoint_font = pygame.font.SysFont(None, 24)
        self._checkpoint_labels = {}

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
        pygame.draw.line(screen, Color.YELLOW, corners[3], corners[0], 4)
        label = get_font("monospace", 16).render("REF", True, REFERENCE_OUTLINE, REFERENCE_COLOR)
        screen.blit(label, (center[0] - label.get_width() // 2, center[1] - Car.CAR_SIZE_Y - label.get_height()))

    def _draw_legend(self, screen, frame: Frame) -> None:
        """Box in the bottom-left corner: what the colours mean, and the reference car's live stats."""
        e = self.engine
        font = get_font("monospace", 15)
        lines = [(Color.BLUE, "Evolved cars (green lines: the best one's sensors)"),
                 (None, "Minimap: green = alive, red = crashed")]
        if frame.companions:
            ref = frame.companions[0]
            vp = ref.vector_physics
            n_cp = max(1, len(ref.checkpoints))
            crossed = int(vp.cp_index[0]) if vp.has_checkpoints else 0
            name = os.path.basename(e.reference_path or "reference")
            lines += [(REFERENCE_COLOR, f"REF: fixed brain ({name})"),
                      (None, f"  {'ALIVE' if vp.alive[0] else 'CRASHED'}  {crossed / n_cp:.2f} laps  "
                             f"cp {crossed}  {float(vp.speed[0]):.0f} px/f"),
                      (None, f"  Camera on {'REF' if e.follow_reference else 'the best car'}: "
                             f"press F for {'the best car' if e.follow_reference else 'REF'}")]
        width = max(font.size(text)[0] for _, text in lines) + 40
        box = pygame.Surface((width, 22 * len(lines) + 12), pygame.SRCALPHA)
        box.fill((10, 10, 15, 190))
        for i, (color, text) in enumerate(lines):
            y = 6 + 22 * i
            if color:
                pygame.draw.rect(box, color, (10, y + 4, 14, 12))
            box.blit(font.render(text, True, (230, 230, 230)), (32, y))
        screen.blit(box, (20, e.HEIGHT - box.get_height() - 20))

    def _checkpoint_label(self, i: int) -> pygame.Surface:
        label = self._checkpoint_labels.get(i)
        if label is None:
            label = self.checkpoint_font.render(str(i), True, (255, 255, 255))
            self._checkpoint_labels[i] = label
        return label

    def draw(self, frame: Frame, lead) -> None:  # pragma: no cover
        e, car_ai = self.engine, frame.car_ai
        screen, cam = e.screen, e.camera
        screen.fill((15, 15, 20))
        screen.blit(e.track.get_surface(), (-cam.offset_x, -cam.offset_y))

        # Checkpoints: start line green, others orange, numbered.
        for i, cp in enumerate(car_ai.checkpoints):
            p1 = cam.apply((cp[0], cp[1]))
            p2 = cam.apply((cp[2], cp[3]))
            color = (255, 165, 0) if i > 0 else (0, 255, 0)
            pygame.draw.line(screen, color, p1, p2, 2)
            screen.blit(self._checkpoint_label(i), ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2))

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
            shifted_center = cam.apply(car_ai.cars[lead].center)
            for hit, _ in car_ai.get_sensors(lead):
                shifted_sensor = cam.apply(hit)
                pygame.draw.line(screen, Color.GREEN, shifted_center, shifted_sensor, 2)
                pygame.draw.circle(screen, Color.RED, shifted_sensor, 4)

        cam_rect = pygame.Rect(cam.offset_x, cam.offset_y, cam.width, cam.height)
        e.minimap.draw(screen, car_ai.cars, cam_rect, (20, 20),
                       highlights=[(r.cars[0].center, REFERENCE_COLOR) for r in frame.companions])
        self._draw_legend(screen, frame)

        nn = self.brain.update(car_ai)
        e.stats_panel.draw(
            screen,
            x_offset=e.WIDTH - e.SIDEBAR_WIDTH, y_offset=0,
            generation=e.generation,
            total_cars=len(car_ai.cars),
            alive=car_ai.remaining_cars,
            time_left=frame.frames_left / SIM_FPS,
            time_limit=frame.max_frames / SIM_FPS,
            best_fitness=car_ai.best_fitness,
            median_fitness=frame.median_fitness,
            max_speed=_max_speed(car_ai.vector_physics),
            best_net_nodes=len(nn.nodes) if nn else 0,
            best_net_conns=len(nn.connections) if nn else 0,
        )
        if nn:
            nn.draw(screen)
        pygame.display.update()
