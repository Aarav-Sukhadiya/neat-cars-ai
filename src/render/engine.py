"""
Training engine: loads the track, runs NEAT, and renders (GUI) or reports (headless).

Flow::

    Engine.run()
      -> start_ai()                    builds the NEAT population, runs it
           -> population.run(run_simulation, max_simulations)
                -> run_simulation()    one generation: one episode per training track,
                                       combine fitness, evaluate held-out tracks,
                                       record stats, update the Hall of Fame, check
                                       termination

Opt-in training options (all off by default, which is the classic single-track run):

* ``train_track_ids`` (``--tracks``): every genome drives every listed track each
  generation; each track's fitness is scaled to roughly laps (``/ (1000 * checkpoints)``)
  and the genome's fitness is its **worst** track (+ 0.001 x the mean to break ties).
* ``eval_track_ids`` (``--eval-tracks``): every ``eval_every`` generations the
  generation's top genomes drive these held-out tracks; results are printed and
  appended to ``data/validation/<run>.csv``. Never affects fitness.
* ``normalize_inputs`` (``--normalize-inputs``): networks see distance / 1920 instead
  of raw pixels, and ties between outputs are broken at random.
* ``random_start`` (``--random-start``): each generation, every track's cars start just
  behind a random checkpoint (the same one for the whole population).
"""

import copy
import csv
import json
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass
from itertools import count
from typing import List, Optional

import neat
import numpy as np
import pygame

from src.ai.car_ai import CarAI
from src.render.camera import Camera
from src.render.car import Car
from src.render.colors import Color
from src.render.minimap import Minimap
from src.render.stats_panel import StatsPanel
from src.render.track import Track

TRACK_CONFIG_PATH = "config/track_config.json"
# One Hall of Fame per track (data/hall_of_fame/<track key>.pkl): fitness values are
# only comparable on the same track.
HALL_OF_FAME_DIR = "data/hall_of_fame"
LEGACY_HALL_OF_FAME_PATH = "data/hall_of_fame.pkl"   # pre per-track format; never loaded
BEST_BRAIN_PATH = "data/best_car_brain.pkl"
NEAT_CHECKPOINT_PREFIX = "data/neat_checkpoints/neat-checkpoint-"

HALL_OF_FAME_SIZE = 16
VALIDATION_DIR = "data/validation"
EVAL_TOP_GENOMES = 16               # genomes driven on held-out tracks
RANDOM_START_BEHIND_PX = 40         # random start: this far behind the chosen checkpoint
MULTI_TRACK_TIEBREAK = 0.001        # weight of the mean (vs the worst track) in multi-track fitness
STAGNATION_GENERATIONS = 50
SIM_FPS = 60.0                      # simulated frames per (virtual) second
HEADLESS_PRINT_INTERVAL = 0.066     # seconds between terminal redraws (~15 FPS)
_ANSI_CLEAR = "\033[H\033[2J\033[3J"


class StagnationTermination(Exception):
    """Raised when no all-time record improved for STAGNATION_GENERATIONS generations."""


class SuccessTermination(Exception):
    """Raised when a generation's survival rate reaches --target-survival."""


class UserQuit(Exception):
    """Raised when the training window is closed."""


def _atomic_pickle(obj, path: str) -> None:
    """Pickle ``obj`` to ``path`` so an interrupted write never leaves a truncated file.

    Writes a temp file next to ``path`` and renames it over ``path`` (atomic on POSIX
    and Windows). On any failure, including Ctrl+C mid-write, the old file is kept.
    """
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            pickle.dump(obj, f)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


@dataclass
class TrackSpec:
    """One track from config/track_config.json, loaded and ready to drive."""
    key: str
    name: str
    image_path: str
    mask_path: str
    checkpoints_path: str
    checkpoints: list
    start_pos: list            # top-left corner of the car box (physics convention)
    start_angle: float
    max_frames: int
    track: Track = None
    camera: Camera = None
    minimap: Minimap = None

    @property
    def lap_scale(self) -> float:
        """Fitness worth about one lap (1000 per checkpoint); 1 if there are none."""
        from src.ai.vector_physics import CHECKPOINT_REWARD
        return CHECKPOINT_REWARD * len(self.checkpoints) if self.checkpoints else 1.0


@dataclass
class EpisodeResult:
    """Per-car outcome of one episode (arrays indexed like the genomes list)."""
    fitness: np.ndarray        # raw max_fitness
    alive: np.ndarray          # survived the timer
    driven_distance: np.ndarray
    frames_alive: np.ndarray
    cp_index: np.ndarray       # checkpoints crossed
    peak_median: float


def _genome_signature(genome) -> str:
    """Identity of a brain for Hall-of-Fame de-duplication (enabled weights, 2 d.p.)."""
    return str([(c.key, round(c.weight, 2)) for c in genome.connections.values() if c.enabled])


class Engine:
    WIDTH = 1900
    HEIGHT = 1080
    SIDEBAR_WIDTH = 400
    FPS = 60

    def __init__(self, neat_config_path: str, debug: bool, max_simulations: int, headless: bool = False,
                 track_id: Optional[int] = None, infinite: bool = False, target_survival: float = 0.0,
                 train_track_ids: Optional[List[int]] = None, eval_track_ids: Optional[List[int]] = None,
                 eval_every: int = 5, normalize_inputs: bool = False, random_start: bool = False,
                 seed: Optional[int] = None):
        """
        Args:
            neat_config_path: Path to the neat-python config file.
            debug: Attach neat-python reporters (stdout stats + checkpoints) in GUI mode.
            max_simulations: Maximum number of generations.
            headless: Run without a window; progress is printed to the terminal.
            track_id: Index into ``tracks`` of config/track_config.json
                      (None = use its ``current_track``).
            infinite: No generation limit and no stagnation termination.
            target_survival: Stop once a generation's survival rate (%) reaches this (0 = off).
                With several training tracks, a car must survive all of them.
            train_track_ids: Train on all of these track ids every generation (excludes
                ``track_id``). Fitness = worst track's fitness / (1000 * checkpoints).
            eval_track_ids: Held-out track ids, driven every ``eval_every`` generations by
                the generation's top genomes (reported only; never affects fitness).
            normalize_inputs: Feed distance / 1920 to the networks and break output ties
                at random. Uses its own Hall of Fame (brains are not interchangeable).
            random_start: Each generation, start every track just behind a random
                checkpoint (the same one for the whole population).
            seed: Seed for random starts and tie-breaking (None = unpredictable).
        """
        pygame.init()
        if not headless:
            # Desktop size (display.Info() reports the *window* size once one exists).
            try:
                desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
            except (AttributeError, IndexError, pygame.error):
                info = pygame.display.Info()
                desk_w, desk_h = info.current_w, info.current_h
            if desk_w <= 0 or desk_h <= 0:
                desk_w, desk_h = 1920, 1080
            Engine.WIDTH = max(800, min(1920, int(desk_w * 0.95)))
            Engine.HEIGHT = max(600, min(1080, int(desk_h * 0.95)))
            Engine.SIDEBAR_WIDTH = min(400, int(Engine.WIDTH * 0.25))
        else:
            Engine.WIDTH = 1920
            Engine.HEIGHT = 1080
            Engine.SIDEBAR_WIDTH = 400

        self.neat_config_path = neat_config_path
        self.debug = debug
        self.max_simulations = max_simulations if not infinite else 999999999
        self.HEADLESS = headless
        self.infinite = infinite
        self.target_survival = target_survival
        self.title = "Neat Cars"

        # All-time records: (value, generation)
        self.all_time_best_fitness = (0.0, 0)
        self.all_time_best_median = (0.0, 0)
        self.all_time_survival_rate = (0.0, 0)
        self.all_time_avg_speed = (0.0, 0)
        self.prev_gen_stats = None

        self.normalize_inputs = normalize_inputs
        self.random_start = random_start
        self.eval_every = max(1, int(eval_every))
        self.rng = np.random.default_rng(seed)
        self.last_eval = None             # latest held-out results: {track key: {...}}
        self.current_episode = None       # (index, count, TrackSpec) of the running episode

        if track_id is not None and train_track_ids:
            raise ValueError("Use either a single track id or a list of training track ids, not both.")
        tracks_dict, current = self._read_track_config()
        if train_track_ids:
            train_keys = self._ids_to_keys(tracks_dict, train_track_ids)
        elif track_id is not None:
            train_keys = self._ids_to_keys(tracks_dict, [track_id])
        else:
            train_keys = [current if current in tracks_dict else "default"]
        eval_keys = self._ids_to_keys(tracks_dict, eval_track_ids or [])
        if len(set(train_keys)) != len(train_keys):
            raise ValueError("A training track is listed twice.")
        overlap = set(train_keys) & set(eval_keys)
        if overlap:
            raise ValueError(f"Held-out tracks must not also be training tracks: {sorted(overlap)}")
        self.train_specs = [self._make_spec(k, tracks_dict.get(k)) for k in train_keys]
        self.eval_specs = [self._make_spec(k, tracks_dict[k]) for k in eval_keys]

        # Single-track attributes (kept for compatibility) describe the first training track.
        primary = self.train_specs[0]
        self.track_key = primary.key
        self.track_image_path = primary.image_path
        self.track_mask_path = primary.mask_path
        self.checkpoints_path = primary.checkpoints_path
        self.decided_car_pos = primary.start_pos
        Car.DEFAULT_ANGLE = primary.start_angle
        CarAI.MAX_FRAMES = primary.max_frames

        # Fitness scales and network inputs differ between these setups, so each gets
        # its own Hall of Fame. The classic setup keeps data/hall_of_fame/<track>.pkl.
        self.run_key = "+".join(train_keys) + ("__norm" if normalize_inputs else "")
        self.hall_of_fame_path = os.path.join(HALL_OF_FAME_DIR, f"{self.run_key}.pkl")

        if not self.HEADLESS:
            pygame.display.set_caption(self.title)
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        else:
            self.screen = None

        self.clock = pygame.time.Clock()
        for spec in self.train_specs + self.eval_specs:
            self._load_spec_images(spec)
        self._use_spec(primary)

        self.checkpoint_font = pygame.font.SysFont(None, 24)
        self._checkpoint_labels = {}

        self.stats_panel = None if self.HEADLESS else StatsPanel(self.SIDEBAR_WIDTH, self.HEIGHT)
        CarAI.NN_POSITION = (self.WIDTH - self.SIDEBAR_WIDTH + 30, 270)

        self.hall_of_fame = self._load_hall_of_fame()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    @staticmethod
    def _read_track_config():
        """``(tracks dict, current_track key)`` from config/track_config.json (empty if absent)."""
        if not os.path.exists(TRACK_CONFIG_PATH):
            return {}, ""
        with open(TRACK_CONFIG_PATH, "r") as f:
            tconfig = json.load(f)
        return tconfig.get("tracks", {}), tconfig.get("current_track", "")

    @staticmethod
    def _ids_to_keys(tracks_dict, ids) -> List[str]:
        keys = list(tracks_dict.keys())
        out = []
        for track_id in ids:
            if not 0 <= track_id < len(keys):
                raise ValueError(f"Invalid track id {track_id}; choose 0-{len(keys) - 1}.")
            out.append(keys[track_id])
        return out

    @staticmethod
    def _make_spec(key: str, track_data: Optional[dict]) -> TrackSpec:
        """Resolve image / mask / checkpoints / start pose of one track entry.

        Missing keys fall back to the legacy defaults (and the current class-level start
        angle / episode length), exactly as the single-track engine always did.
        """
        track_data = track_data or {}
        image = track_data.get("image", "assets/track.png")
        cps_path = track_data.get("checkpoints", "data/checkpoints.json")
        checkpoints = []
        if cps_path and os.path.exists(cps_path):
            with open(cps_path, "r") as f:
                checkpoints = json.load(f)
        centre = track_data.get("start_pos", [200, 950])
        return TrackSpec(
            key=key, name=track_data.get("name", key),
            image_path=image, mask_path=track_data.get("mask", image),
            checkpoints_path=cps_path, checkpoints=checkpoints,
            # start_pos is the car's centre; the physics uses its top-left corner.
            start_pos=[centre[0] - Car.CAR_SIZE_X / 2, centre[1] - Car.CAR_SIZE_Y / 2],
            start_angle=track_data.get("start_angle", Car.DEFAULT_ANGLE),
            max_frames=track_data.get("max_frames", CarAI.MAX_FRAMES),
        )

    def _load_hall_of_fame(self) -> list:
        """Load this track's Hall of Fame. A file that can't be unpickled is moved aside
        to ``<path>.corrupt`` (instead of being overwritten by the next generation)."""
        path = self.hall_of_fame_path
        try:
            with open(path, "rb") as f:
                hall_of_fame = pickle.load(f)
        except FileNotFoundError:
            print(f"No Hall of Fame for '{self.run_key}' ({path}). Starting fresh.")
            if os.path.exists(LEGACY_HALL_OF_FAME_PATH):
                print(f"  Note: '{LEGACY_HALL_OF_FAME_PATH}' (old shared format) is not loaded. "
                      f"If it was trained on this track, move it to '{path}'.")
            return []
        except Exception as e:   # truncated / garbage / incompatible pickle
            backup = path + ".corrupt"
            os.replace(path, backup)
            print(f"Warning: Hall of Fame '{path}' could not be read "
                  f"({type(e).__name__}: {e}); moved it to '{backup}'. Starting fresh.")
            return []
        print(f"Loaded {len(hall_of_fame)} elite cars from Hall of Fame '{path}'!")
        return hall_of_fame

    def _load_spec_images(self, spec: TrackSpec) -> None:
        """Load a track's visual image and collision mask, and build its camera + minimap."""
        try:
            track_img = pygame.image.load(spec.image_path)
            track_mask_img = pygame.image.load(spec.mask_path)
        except (pygame.error, FileNotFoundError) as e:
            # Training on a blank (all-wall) track would kill every car on frame 1
            # forever, so fail loudly instead.
            hint = "" if pygame.image.get_extended() else \
                " (this pygame build has no PNG support; reinstall pygame/pygame-ce)"
            raise RuntimeError(f"Could not load track image '{spec.image_path}' / "
                               f"mask '{spec.mask_path}': {e}{hint}") from e

        track_w, track_h = track_img.get_size()
        spec.track = Track(track_w, track_h)
        spec.track.surface.blit(track_img, (0, 0))
        spec.track.mask_surface.blit(track_mask_img, (0, 0))

        spec.camera = Camera(self.WIDTH - self.SIDEBAR_WIDTH, self.HEIGHT, track_w, track_h)
        spec.minimap = Minimap(self.SIDEBAR_WIDTH - 40, (self.SIDEBAR_WIDTH - 40) * (track_h / track_w),
                               track_w, track_h)
        spec.minimap.set_track_surface(spec.track.surface)

    def _use_spec(self, spec: TrackSpec) -> None:
        """Make ``spec`` the track that is drawn and driven (``self.track`` / camera / minimap)."""
        self.track, self.camera, self.minimap = spec.track, spec.camera, spec.minimap
        CarAI.MAX_FRAMES = spec.max_frames

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def handle_events(self) -> bool:
        """Pump events so the OS doesn't consider the window frozen.

        Raises :class:`UserQuit` when the window is closed (``start_ai`` saves the best
        genome before exiting).
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise UserQuit()
        return True

    def _save_best(self, genome) -> None:
        os.makedirs(os.path.dirname(BEST_BRAIN_PATH), exist_ok=True)
        _atomic_pickle(genome, BEST_BRAIN_PATH)
        print(f"Saved best genome to '{BEST_BRAIN_PATH}'!")

    def start_ai(self) -> None:
        config = neat.config.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            self.neat_config_path
        )

        self.population = neat.Population(config)

        # Genomes loaded from disk may use node ids beyond the fresh population's counter;
        # advance it so mutations never create duplicate node ids.
        if self.hall_of_fame:
            max_node_id = max((max(g.nodes) for _, g in self.hall_of_fame if g.nodes), default=-1)
            if max_node_id >= 0:
                config.genome_config.node_indexer = count(max_node_id + 1)

        if self.debug and not self.HEADLESS:
            os.makedirs(os.path.dirname(NEAT_CHECKPOINT_PREFIX), exist_ok=True)
            self.population.add_reporter(neat.StdOutReporter(True))
            self.population.add_reporter(neat.StatisticsReporter())
            self.population.add_reporter(neat.Checkpointer(5, filename_prefix=NEAT_CHECKPOINT_PREFIX))

        # Kept as attributes for backwards compatibility.
        self.StagnationTermination = StagnationTermination
        self.SuccessTermination = SuccessTermination

        try:
            winner = self.population.run(self.run_simulation, self.max_simulations)
            self._save_best(winner)
        except (SuccessTermination, StagnationTermination) as stop:
            if isinstance(stop, SuccessTermination):
                print(f"\n[🏆] TARGET REACHED: Map Solved! Survival rate reached or exceeded {self.target_survival}%.")
            else:
                print(f"\n[!] Training terminated: All records have stagnated for more than "
                      f"{STAGNATION_GENERATIONS} generations.")
            if self.hall_of_fame:
                self._save_best(self.hall_of_fame[0][1])
            if self.HEADLESS:
                sys.exit(0)
        except (KeyboardInterrupt, UserQuit):
            # Ctrl+C or window closed: the only ways to stop an --infinite run.
            print("\n[!] Training stopped by user.")
            if self.hall_of_fame:
                self._save_best(self.hall_of_fame[0][1])

    def _inject_hall_of_fame(self, config):
        """On generation 0, replace the first genomes with Hall-of-Fame clones.

        Only done once: re-injecting every generation (hyper-elitism) destroys diversity,
        and NEAT's own ``elitism`` already preserves the best genomes between generations.
        """
        pop_keys = list(self.population.population.keys())
        for k, (_, elite_genome) in zip(pop_keys, self.hall_of_fame):
            cloned = copy.deepcopy(elite_genome)
            cloned.key = k
            self.population.population[k] = cloned
        self.population.species.speciate(config, self.population.population, self.population.generation)
        return list(self.population.population.items())

    def run_simulation(self, genomes: List, config: neat.Config) -> None:
        """NEAT fitness function: simulate one generation and record its statistics."""
        if self.hall_of_fame and self.population.generation == 0:
            genomes = self._inject_hall_of_fame(config)

        results = []
        n_tracks = len(self.train_specs)
        for i, spec in enumerate(self.train_specs):
            self.current_episode = (i, n_tracks, spec)
            start_pos, start_angle, checkpoints = self._episode_start(spec)
            results.append(self._run_episode(genomes, config, spec, start_pos, start_angle, checkpoints,
                                             count_generation=(i == 0)))
        self.current_episode = None
        gen = CarAI.TOTAL_GENERATIONS

        if n_tracks == 1:
            # Classic run: genome.fitness is the raw fitness CarAI already wrote.
            survived = results[0].alive
            peak_median = results[0].peak_median
        else:
            combined = self._combine_track_fitness([r.fitness for r in results])
            for (_, g), fit in zip(genomes, combined.tolist()):
                g.fitness = fit
            survived = np.logical_and.reduce([r.alive for r in results])
            peak_median = float(min(r.peak_median / spec.lap_scale
                                    for r, spec in zip(results, self.train_specs)))

        # Average speed of the generation's fittest genome (dead or alive), over all tracks.
        fits = [g.fitness if g.fitness is not None else -9999 for _, g in genomes]
        best_i = int(np.argmax(fits)) if fits else 0
        dist = sum(float(r.driven_distance[best_i]) for r in results) if fits else 0.0
        frames = sum(int(r.frames_alive[best_i]) for r in results) if fits else 0
        best_avg_speed = dist / max(1, frames) * SIM_FPS

        if self.eval_specs and (gen == 1 or gen % self.eval_every == 0):
            self._evaluate(genomes, config, gen)

        self._end_generation(gen, genomes, survived, best_avg_speed, peak_median)

    def _combine_track_fitness(self, raw_per_track) -> np.ndarray:
        """Multi-track fitness from each track's raw fitness array (one per training track).

        Each track is scaled to ~laps (``/ lap_scale``) so long and short tracks weigh the
        same, then the **worst** track decides, plus a small share of the mean to break
        near-ties. (A plain mean let a brain that blasts 50 laps round the easiest track
        but crashes at once elsewhere beat brains that were decent on every track.)
        """
        per_track = np.stack([np.asarray(f, dtype=np.float64) / spec.lap_scale
                              for f, spec in zip(raw_per_track, self.train_specs)])
        return per_track.min(axis=0) + MULTI_TRACK_TIEBREAK * per_track.mean(axis=0)

    # pragma: no cover
    def _run_episode(self, genomes: List, config: neat.Config, spec: TrackSpec, start_pos, start_angle,
                     checkpoints, count_generation: bool = True, render: bool = True) -> EpisodeResult:
        """Drive every genome on one track until all cars are dead or time runs out.

        ``render=False`` skips drawing / terminal output (used for held-out evaluation).
        """
        self._use_spec(spec)
        Car.DEFAULT_ANGLE = start_angle
        if render and not self.HEADLESS and len(self.train_specs) > 1:
            pygame.display.set_caption(f"{self.title} - {spec.name}")
        car_ai = CarAI(genomes, config, start_pos, spec.track, checkpoints=checkpoints,
                       input_scale=(1.0 / Car.SENSORS_DRAW_DISTANCE) if self.normalize_inputs else None,
                       tie_rng=self.rng if self.normalize_inputs else None,
                       count_generation=count_generation)
        vp = car_ai.vector_physics
        total_cars = len(car_ai.cars)
        frame_count = 0
        gen_best_median = 0.0
        last_print_time = 0.0

        while True:
            if render and not self.HEADLESS and car_ai.cars:
                # Camera follows the fittest alive car (first on ties).
                alive_idx = np.flatnonzero(vp.alive)
                lead = int(alive_idx[np.argmax(vp.max_fitness[alive_idx])]) if len(alive_idx) else 0
                self.camera.update(car_ai.cars[lead].center)

            self.handle_events()

            car_ai.compute(self.track.mask_surface)
            frame_count += 1

            frames_left = max(0, CarAI.MAX_FRAMES - frame_count)

            if car_ai.remaining_cars == 0 or frames_left <= 0:
                break

            # ---- Per-frame metrics (vectorised) ----
            alive_idx = np.flatnonzero(vp.alive)
            # Each genome's fitness equals its car's max_fitness (frozen once it dies).
            median_fitness = float(np.median(vp.max_fitness.astype(np.float64))) if total_cars else 0.0
            gen_best_median = max(gen_best_median, median_fitness)
            if not render:
                continue

            max_speed = max(0.0, float(vp.speed[alive_idx].max())) if len(alive_idx) else 0.0
            best_car_idx = int(alive_idx[np.argmax(vp.max_fitness[alive_idx])]) if len(alive_idx) else None
            best_net_nodes = len(car_ai.best_nn.nodes) if car_ai.best_nn else 0
            best_net_conns = len(car_ai.best_nn.connections) if car_ai.best_nn else 0

            if self.HEADLESS:
                current_time = time.time()
                if current_time - last_print_time > HEADLESS_PRINT_INTERVAL:
                    last_print_time = current_time
                    self._print_headless(car_ai, total_cars, frames_left, median_fitness,
                                         max_speed * SIM_FPS, best_net_nodes, best_net_conns)
            else:
                self._render_frame(car_ai, best_car_idx, total_cars, frames_left, median_fitness,
                                   max_speed, best_net_nodes, best_net_conns)

        n = len(car_ai.cars)
        return EpisodeResult(
            fitness=vp.max_fitness.copy(), alive=vp.alive.copy(),
            driven_distance=vp.driven_distance.copy(), frames_alive=vp.frames_alive.copy(),
            cp_index=vp.cp_index.copy() if vp.has_checkpoints else np.zeros(n, dtype=np.int32),
            peak_median=gen_best_median)

    # ------------------------------------------------------------------
    # Random starts and held-out evaluation
    # ------------------------------------------------------------------

    @staticmethod
    def _pose_is_clear(wall: np.ndarray, cx: float, cy: float, angle: float, ahead: float) -> bool:
        """The car box at (cx, cy) heading ``angle``, and ``ahead`` px of road in front, are free."""
        h, w = wall.shape
        r = math.radians(360 - angle)
        c, s = math.cos(r), math.sin(r)
        half = Car.CAR_SIZE_X / 2
        pts = [(cx + dx * c - dy * s, cy + dx * s + dy * c) for dx in (-half, half) for dy in (-half, half)]
        pts += [(cx + c * d, cy + s * d) for d in np.arange(0, ahead, 5.0)]
        return all(0 <= x < w and 0 <= y < h and not wall[int(y), int(x)] for x, y in pts)

    def _episode_start(self, spec: TrackSpec):
        """``(top-left start, angle, checkpoints)`` for this generation's episode on ``spec``.

        With ``random_start``, the cars start RANDOM_START_BEHIND_PX behind a random
        checkpoint, heading along the road, and the checkpoint list is rotated so that one
        comes first. Falls back to the configured start if no clear pose is found.
        """
        cps = spec.checkpoints
        if not self.random_start or len(cps) < 3:
            return spec.start_pos, spec.start_angle, cps
        wall = CarAI._get_track_pixels(spec.track.mask_surface) == 255
        mids = np.array([((c[0] + c[2]) / 2, (c[1] + c[3]) / 2) for c in cps], dtype=np.float64)
        n = len(cps)
        for _ in range(20):
            k = int(self.rng.integers(n))
            d = mids[(k + 1) % n] - mids[k - 1]
            norm = math.hypot(*d)
            if norm == 0:
                continue
            d /= norm
            cx, cy = mids[k] - d * RANDOM_START_BEHIND_PX
            angle = math.degrees(math.atan2(-d[1], d[0]))
            if self._pose_is_clear(wall, cx, cy, angle, RANDOM_START_BEHIND_PX):
                return ([cx - Car.CAR_SIZE_X / 2, cy - Car.CAR_SIZE_Y / 2], angle,
                        list(cps[k:]) + list(cps[:k]))
        return spec.start_pos, spec.start_angle, cps

    def _evaluate(self, genomes: List, config: neat.Config, gen: int) -> None:
        """Drive the generation's top genomes on every held-out track (copies: fitness of
        the real genomes is untouched); store, log and print laps / survival."""
        ranked = sorted(genomes, key=lambda kg: kg[1].fitness if kg[1].fitness is not None else -math.inf,
                        reverse=True)[:EVAL_TOP_GENOMES]
        copies = [(k, copy.deepcopy(g)) for k, g in ranked]
        results = {}
        for spec in self.eval_specs:
            r = self._run_episode(copies, config, spec, spec.start_pos, spec.start_angle, spec.checkpoints,
                                  count_generation=False, render=False)
            laps = r.cp_index / max(1, len(spec.checkpoints))
            results[spec.key] = dict(name=spec.name, best_laps=float(laps.max()),
                                     median_laps=float(np.median(laps)),
                                     survival=float(r.alive.mean() * 100.0))
        self._use_spec(self.train_specs[0])
        Car.DEFAULT_ANGLE = self.train_specs[0].start_angle
        self.last_eval = {"gen": gen, "tracks": results}

        os.makedirs(VALIDATION_DIR, exist_ok=True)
        path = os.path.join(VALIDATION_DIR, f"{self.run_key}.csv")
        new_file = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["generation", "track", f"best_laps_top{EVAL_TOP_GENOMES}",
                                 f"median_laps_top{EVAL_TOP_GENOMES}", "survival_pct"])
            for key, res in results.items():
                writer.writerow([gen, key, f"{res['best_laps']:.3f}", f"{res['median_laps']:.3f}",
                                 f"{res['survival']:.1f}"])
        if not self.HEADLESS:
            print(f"[held-out, gen {gen}] " + "; ".join(
                f"{res['name']}: best {res['best_laps']:.2f} laps, {res['survival']:.0f}% survived"
                for res in results.values()))

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _print_headless(self, car_ai, total_cars, frames_left, median_fitness, max_speed_sec,
                        best_net_nodes, best_net_conns) -> None:
        bar = "=================================================="
        lines = [
            bar,
            f" NEAT CARS (HEADLESS MODE) - GENERATION {car_ai.TOTAL_GENERATIONS}",
            bar,
            *([f" Track         : {self.current_episode[2].name} "
               f"({self.current_episode[0] + 1}/{self.current_episode[1]})"]
              if self.current_episode and self.current_episode[1] > 1 else []),
            f" Alive Cars    : {car_ai.remaining_cars} / {total_cars}",
            f" Time Left     : {frames_left / SIM_FPS:.1f}s / {CarAI.MAX_FRAMES / SIM_FPS:.1f}s (Virtual)",
            f" Best Fitness  : {car_ai.best_fitness:,.1f}",
            f" Median Fitness: {median_fitness:,.1f}",
            f" Survival Rate : {(car_ai.remaining_cars / total_cars * 100.0):.1f}%",
            f" Live Top Speed: {max_speed_sec:,.1f} px/s",
            f" Brain Size    : {best_net_nodes} Nodes / {best_net_conns} Conns",
            bar,
        ]
        if self.prev_gen_stats:
            p = self.prev_gen_stats
            lines += [
                f" PREVIOUS GENERATION (Gen {p['gen']})",
                bar,
                f" Best Fitness  : {p['best_fitness']:,.1f}",
                f" Peak Median   : {p['median_fitness']:,.1f}",
                f" Survival Rate : {p['survival_rate']:.1f}%",
                f" Avg Speed     : {p['avg_speed']:,.1f} px/s",
                bar,
            ]
        if self.last_eval:
            lines += [f" HELD-OUT TRACKS (Gen {self.last_eval['gen']}, top {EVAL_TOP_GENOMES} genomes)", bar]
            lines += [f" {res['name'][:20]:20s}: best {res['best_laps']:5.2f} laps, "
                      f"median {res['median_laps']:5.2f}, {res['survival']:5.1f}% survived"
                      for res in self.last_eval["tracks"].values()]
            lines += [bar]
        lines += [
            " ALL-TIME RECORDS (Across Generations)",
            bar,
            f" Highest Fitness      : {self.all_time_best_fitness[0]:,.1f} (Gen {self.all_time_best_fitness[1]})",
            f" Highest Median Score : {self.all_time_best_median[0]:,.1f} (Gen {self.all_time_best_median[1]})",
            f" Highest Survival Rate: {self.all_time_survival_rate[0]:.1f} % (Gen {self.all_time_survival_rate[1]})",
            f" Highest Avg Speed    : {self.all_time_avg_speed[0]:,.1f} px/s (Gen {self.all_time_avg_speed[1]})",
            bar,
        ]
        clear = _ANSI_CLEAR if os.name != "nt" else ""
        if os.name == "nt":
            os.system("cls")
        sys.stdout.write(clear + "\n".join(lines) + "\n")
        sys.stdout.flush()

    def _checkpoint_label(self, i: int) -> pygame.Surface:
        label = self._checkpoint_labels.get(i)
        if label is None:
            label = self.checkpoint_font.render(str(i), True, (255, 255, 255))
            self._checkpoint_labels[i] = label
        return label

    def _render_frame(self, car_ai, best_car_idx, total_cars, frames_left, median_fitness,
                      max_speed, best_net_nodes, best_net_conns) -> None:  # pragma: no cover
        screen = self.screen
        cam = self.camera
        screen.fill((15, 15, 20))
        screen.blit(self.track.get_surface(), (-cam.offset_x, -cam.offset_y))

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

        if best_car_idx is not None:
            best_car = car_ai.cars[best_car_idx]
            shifted_center = cam.apply(best_car.center)
            for hit, _ in car_ai.get_sensors(best_car_idx):
                shifted_sensor = cam.apply(hit)
                pygame.draw.line(screen, Color.GREEN, shifted_center, shifted_sensor, 2)
                pygame.draw.circle(screen, Color.RED, shifted_sensor, 4)

        cam_rect = pygame.Rect(cam.offset_x, cam.offset_y, cam.width, cam.height)
        self.minimap.draw(screen, car_ai.cars, cam_rect, (20, 20))

        self.stats_panel.draw(
            screen,
            x_offset=self.WIDTH - self.SIDEBAR_WIDTH, y_offset=0,
            generation=car_ai.TOTAL_GENERATIONS,
            total_cars=total_cars,
            alive=car_ai.remaining_cars,
            time_left=frames_left / SIM_FPS,
            time_limit=CarAI.MAX_FRAMES / SIM_FPS,
            best_fitness=car_ai.best_fitness,
            median_fitness=median_fitness,
            max_speed=max_speed,
            best_net_nodes=best_net_nodes,
            best_net_conns=best_net_conns
        )

        if car_ai.best_nn:
            car_ai.best_nn.draw(screen)

        pygame.display.update()

    # ------------------------------------------------------------------
    # End of generation: records, Hall of Fame, termination
    # ------------------------------------------------------------------

    def _end_generation(self, gen: int, genomes: List, survived, best_avg_speed: float,
                        gen_best_median: float) -> None:
        """Update records, the Hall of Fame and check termination.

        Args:
            survived: per-genome bool, survived the timer (on every training track).
            best_avg_speed: average speed (px/s) of the generation's fittest genome.
            gen_best_median: peak median fitness during the generation.
        """
        n_cars = len(genomes)
        survivors = [g for (_, g), alive in zip(genomes, survived) if alive]
        survival_rate = (len(survivors) / n_cars) * 100.0 if n_cars else 0.0

        # Median record uses the whole pack (so 2 lucky survivors can't skew it).
        if gen_best_median > self.all_time_best_median[0]:
            self.all_time_best_median = (gen_best_median, gen)

        if best_avg_speed > self.all_time_avg_speed[0]:
            self.all_time_avg_speed = (best_avg_speed, gen)

        # Best fitness and survival records require surviving the full timer.
        best_survivor_fit = 0.0
        if survivors:
            best_survivor_fit = max([g.fitness for g in survivors if g.fitness is not None] + [0.0])
            if best_survivor_fit > self.all_time_best_fitness[0]:
                self.all_time_best_fitness = (best_survivor_fit, gen)
            if survival_rate > self.all_time_survival_rate[0]:
                self.all_time_survival_rate = (survival_rate, gen)

        self.prev_gen_stats = {
            'gen': gen,
            'best_fitness': best_survivor_fit,
            'median_fitness': gen_best_median,
            'survival_rate': survival_rate,
            'avg_speed': best_avg_speed
        }

        self._update_hall_of_fame(genomes)

        if self.target_survival > 0 and survival_rate >= self.target_survival:
            raise SuccessTermination()

        stale = all(gen - record[1] > STAGNATION_GENERATIONS for record in
                    (self.all_time_best_fitness, self.all_time_best_median, self.all_time_survival_rate))
        if not self.infinite and stale:
            raise StagnationTermination()

    def _update_hall_of_fame(self, genomes) -> None:
        """Keep the top HALL_OF_FAME_SIZE distinct brains ever seen, and persist them.

        Candidates are sorted by fitness (stable: older entries win ties) and only the
        genomes that actually make the cut are deep-copied.
        """
        candidates = list(self.hall_of_fame)
        new_ids = set()
        for _, g in genomes:
            if g.fitness is not None:
                candidates.append((g.fitness, g))
                new_ids.add(id(g))

        unique_hof = {}
        for fit, g in sorted(candidates, key=lambda x: x[0], reverse=True):
            signature = _genome_signature(g)
            if signature not in unique_hof:
                unique_hof[signature] = (fit, g)
            if len(unique_hof) >= HALL_OF_FAME_SIZE:
                break

        old_ids = {id(g) for _, g in self.hall_of_fame}
        self.hall_of_fame = [
            (fit, copy.deepcopy(g) if id(g) in new_ids and id(g) not in old_ids else g)
            for fit, g in unique_hof.values()
        ]

        try:
            os.makedirs(os.path.dirname(self.hall_of_fame_path), exist_ok=True)
            _atomic_pickle(self.hall_of_fame, self.hall_of_fame_path)
        except OSError as e:
            print(f"Warning: could not save Hall of Fame: {e}")

    # pragma: no cover
    def run(self) -> None:
        try:
            self.handle_events()
        except UserQuit:
            pygame.quit()
            return
        self.start_ai()
        pygame.quit()
