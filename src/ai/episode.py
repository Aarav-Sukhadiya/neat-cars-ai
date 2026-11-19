"""One episode: every genome drives one track until all cars are dead or time runs out.

:func:`run_episode` builds the cars (:class:`~src.ai.car_ai.CarAI`), steps them frame by
frame and returns each car's outcome. What happens between frames (drawing a window,
printing to the terminal, or nothing) is up to an :class:`EpisodeObserver`; see
``src/render/displays.py`` for the window and terminal ones.
"""

import copy
from dataclasses import dataclass, field
from typing import List, NamedTuple, Optional, Sequence

import neat
import numpy as np

from src.ai.car_ai import CarAI
from src.tracks import LoadedTrack


class StartPose(NamedTuple):
    """Where an episode's cars start."""
    pos: list            # top-left corner of the car box (the physics convention)
    angle: float
    checkpoints: list    # in the order they must be crossed

    @classmethod
    def of(cls, track: LoadedTrack) -> "StartPose":
        """The track's configured start."""
        return cls(track.start_pos, track.start_angle, track.checkpoints)


@dataclass
class EpisodeResult:
    """Per-car outcome of one episode (arrays indexed like the genomes list)."""
    fitness: np.ndarray        # raw max_fitness
    alive: np.ndarray          # survived the timer
    driven_distance: np.ndarray
    frames_alive: np.ndarray
    cp_index: np.ndarray       # checkpoints crossed
    peak_median: float         # highest median fitness reached during the episode


@dataclass
class Frame:
    """What an observer sees after each frame that the episode continues past."""
    car_ai: CarAI
    track: LoadedTrack
    frame: int
    frames_left: int
    max_frames: int
    median_fitness: float
    companions: list = field(default_factory=list)   # one CarAI (one car) per companion genome


class EpisodeObserver:
    """Hooks into an episode. The default does nothing (e.g. headless held-out evaluation)."""

    def on_start(self, car_ai: CarAI, track: LoadedTrack) -> None:
        pass

    def on_frame(self, frame: Frame) -> None:
        """After every frame the episode continues past."""

    def on_end(self, frame: Frame) -> None:
        """Once, after the last frame (every car crashed, or time ran out), even if the
        episode lasted a single frame."""


def run_episode(genomes: List, config: neat.Config, track: LoadedTrack,
                start: Optional[StartPose] = None, *, max_frames: Optional[int] = None,
                input_scale: Optional[float] = None, tie_rng: Optional[np.random.Generator] = None,
                backend: Optional[str] = None, observer: Optional[EpisodeObserver] = None,
                companions: Sequence = ()) -> EpisodeResult:
    """Drive one car per genome on ``track`` and return every car's outcome.

    Args:
        genomes: ``[(key, genome), ...]``. Each genome's ``fitness`` is updated as it drives.
        start: start pose (default: the track's configured start).
        max_frames: episode length (default: the track's ``max_frames``).
        input_scale, tie_rng, backend: passed to :class:`CarAI` (see :class:`~src.ai.brain.PopulationBrain`).
        observer: ``on_frame`` after every frame the episode continues past, ``on_end``
            once after the last one.
        companions: genomes driven alongside on the same track and start, for display only
            (e.g. a fixed reference brain): each in its own :class:`CarAI` with raw inputs,
            visible to the observer as ``Frame.companions``. They are not in the result, don't
            keep the episode going, and can't change the population's fitness.
    """
    start = start or StartPose.of(track)
    max_frames = track.max_frames if max_frames is None else max_frames
    observer = observer or EpisodeObserver()

    car_ai = CarAI(genomes, config, start.pos, track.track, checkpoints=start.checkpoints,
                   start_angle=start.angle, input_scale=input_scale, tie_rng=tie_rng, backend=backend)
    vp = car_ai.vector_physics
    n = len(car_ai.cars)
    companion_ais = [CarAI([(-(k + 1), copy.deepcopy(g))], config, start.pos, track.track,
                           checkpoints=start.checkpoints, start_angle=start.angle, backend=backend)
                     for k, g in enumerate(companions)]
    observer.on_start(car_ai, track)

    frame = 0
    peak_median = 0.0
    while True:
        car_ai.compute(track.wall_pixels)
        for companion in companion_ais:
            companion.compute(track.wall_pixels)
        frame += 1
        frames_left = max(0, max_frames - frame)
        if car_ai.remaining_cars == 0 or frames_left <= 0:
            break
        # Each genome's fitness equals its car's max_fitness (frozen once it dies).
        median = float(np.median(vp.max_fitness.astype(np.float64))) if n else 0.0
        peak_median = max(peak_median, median)
        observer.on_frame(Frame(car_ai, track, frame, frames_left, max_frames, median, companion_ais))

    median = float(np.median(vp.max_fitness.astype(np.float64))) if n else 0.0
    observer.on_end(Frame(car_ai, track, frame, frames_left, max_frames, median, companion_ais))

    return EpisodeResult(
        fitness=vp.max_fitness.copy(), alive=vp.alive.copy(),
        driven_distance=vp.driven_distance.copy(), frames_alive=vp.frames_alive.copy(),
        cp_index=vp.cp_index.copy() if vp.has_checkpoints else np.zeros(n, dtype=np.int32),
        peak_median=peak_median)
