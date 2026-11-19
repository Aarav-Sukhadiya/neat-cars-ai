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
import math
import os
import sys
from itertools import count
from typing import List, Optional

import neat
import numpy as np
import pygame

from src.ai.brain import load_brain
from src.ai.episode import EpisodeResult, StartPose, run_episode
from src.ai.run_memory import (STAGNATION_GENERATIONS, RunMemory, StagnationTermination,  # noqa: F401
                               SuccessTermination)
from src.ai.vector_physics import pose_is_clear
from src.track_geometry import SPAWN_BEHIND_PX, checkpoint_midpoint, heading_deg, spawn_behind
from src.render.camera import Camera
from src.render.car import Car
from src.render.displays import SIM_FPS, ProgressPump, TerminalDisplay, WindowDisplay
from src.render.minimap import Minimap
from src.tracks import TRACK_CONFIG_PATH, LoadedTrack, TrackCatalog

NEAT_CHECKPOINT_DIR = "neat_checkpoints"   # under data_dir, GUI mode with debug reporters
EVAL_TOP_GENOMES = 16               # genomes driven on held-out tracks
MULTI_TRACK_TIEBREAK = 0.001        # weight of the mean (vs the worst track) in multi-track fitness


class UserQuit(Exception):
    """Raised when the training window is closed."""


class Engine:
    WIDTH = 1900
    HEIGHT = 1080
    SIDEBAR_WIDTH = 460
    MINIMAP_WIDTH = 240
    FPS = 60

    def __init__(self, neat_config_path: str, debug: bool, max_simulations: int, headless: bool = False,
                 track_id: Optional[int] = None, infinite: bool = False, target_survival: float = 0.0,
                 train_track_ids: Optional[List[int]] = None, eval_track_ids: Optional[List[int]] = None,
                 eval_every: int = 5, normalize_inputs: bool = False, random_start: bool = False,
                 seed: Optional[int] = None, track_config_path: str = TRACK_CONFIG_PATH,
                 data_dir: str = "data", reference_brain: Optional[str] = None,
                 pop_size: Optional[int] = None):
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
            track_config_path: The track catalog to load tracks from.
            reference_brain: A brain file (e.g. ``data/edited/fixed_brain.pkl``) driven every
                generation, unchanged, on each training track from the population's start
                pose, as a fixed yardstick. Never part of the population; always raw inputs.
            pop_size: Cars per generation (None = ``pop_size`` in the NEAT config).
            data_dir: Where the run's files go (Hall of Fame, best brain, validation log,
                NEAT checkpoints); see :mod:`src.ai.run_memory`.

        Raises:
            src.tracks.TrackError: an unknown track id, or a track that can't be loaded.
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
            Engine.SIDEBAR_WIDTH = max(340, min(460, int(Engine.WIDTH * 0.3)))
        else:
            Engine.WIDTH = 1920
            Engine.HEIGHT = 1080
            Engine.SIDEBAR_WIDTH = 460

        self.neat_config_path = neat_config_path
        self.debug = debug
        self.max_simulations = max_simulations if not infinite else 999999999
        self.HEADLESS = headless
        self.infinite = infinite
        self.target_survival = target_survival
        self.data_dir = data_dir
        self.pop_size = pop_size
        self.title = "Neat Cars"

        self.normalize_inputs = normalize_inputs
        self.random_start = random_start
        self.eval_every = max(1, int(eval_every))
        self.rng = np.random.default_rng(seed)
        self.last_eval = None             # latest held-out results: {track key: {...}}
        self.reference = load_brain(reference_brain)[0] if reference_brain else None
        self.reference_path = reference_brain
        self.last_reference = None        # {"gen": n, "tracks": {key: {laps, survived, ...}}}
        self.follow_reference = False     # GUI: camera follows the reference car (F toggles)
        self.current_episode = None       # (index, count, LoadedTrack) of the running episode
        self.generation = 0               # generation being simulated (1-based)

        if track_id is not None and train_track_ids:
            raise ValueError("Use either a single track id or a list of training track ids, not both.")
        catalog = TrackCatalog(track_config_path)
        if train_track_ids:
            train_keys = catalog.keys_for(train_track_ids)
        elif track_id is not None:
            train_keys = catalog.keys_for([track_id])
        else:
            train_keys = [catalog.current_key]
        eval_keys = catalog.keys_for(eval_track_ids or [])
        if len(set(train_keys)) != len(train_keys):
            raise ValueError("A training track is listed twice.")
        overlap = set(train_keys) & set(eval_keys)
        if overlap:
            raise ValueError(f"Held-out tracks must not also be training tracks: {sorted(overlap)}")
        self.train_specs: List[LoadedTrack] = [catalog.load(k) for k in train_keys]
        self.eval_specs: List[LoadedTrack] = [catalog.load(k) for k in eval_keys]

        # Single-track attributes (kept for compatibility) describe the first training track.
        primary = self.train_specs[0]
        self.track_key = primary.key
        self.track_image_path = primary.image_path
        self.track_mask_path = primary.mask_path
        self.checkpoints_path = primary.checkpoints_path
        self.decided_car_pos = primary.start_pos

        # Fitness scales and network inputs differ between these setups, so each gets
        # its own run memory (Hall of Fame, validation log). Classic: <data_dir>/hall_of_fame/<track>.pkl.
        self.run_key = "+".join(train_keys) + ("__norm" if normalize_inputs else "")

        if not self.HEADLESS:
            pygame.display.set_caption(self.title)
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        else:
            self.screen = None

        self.clock = pygame.time.Clock()
        # Camera + minimap per track: {track key: (Camera, Minimap)}.
        self._views = {spec.key: self._make_views(spec) for spec in self.train_specs + self.eval_specs}
        self._use_spec(primary)


        self.memory = RunMemory(self.run_key, data_dir, target_survival=target_survival, infinite=infinite)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _make_views(self, spec: LoadedTrack):
        """Camera and minimap for one track."""
        camera = Camera(self.WIDTH - self.SIDEBAR_WIDTH, self.HEIGHT, spec.width, spec.height)
        minimap = Minimap(self.MINIMAP_WIDTH, self.MINIMAP_WIDTH * (spec.height / spec.width), spec.width, spec.height)
        minimap.set_track_surface(spec.track.surface)
        return camera, minimap

    def _use_spec(self, spec: LoadedTrack) -> None:
        """Make ``spec`` the track that is drawn (``self.track`` / camera / minimap)."""
        self.track = spec.track
        self.camera, self.minimap = self._views[spec.key]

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
            if event.type == pygame.KEYDOWN and event.key == pygame.K_f and self.reference is not None:
                self.follow_reference = not self.follow_reference
        return True

    def start_ai(self) -> None:
        config = neat.config.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            self.neat_config_path
        )
        if self.pop_size:
            config.pop_size = self.pop_size

        self.population = neat.Population(config)

        # Genomes loaded from disk may use node ids beyond the fresh population's counter;
        # advance it so mutations never create duplicate node ids.
        if self.memory.hall_of_fame:
            max_node_id = max((max(g.nodes) for _, g in self.memory.hall_of_fame if g.nodes), default=-1)
            if max_node_id >= 0:
                config.genome_config.node_indexer = count(max_node_id + 1)

        if self.debug and not self.HEADLESS:
            checkpoint_dir = os.path.join(self.data_dir, NEAT_CHECKPOINT_DIR)
            os.makedirs(checkpoint_dir, exist_ok=True)
            self.population.add_reporter(neat.StdOutReporter(True))
            self.population.add_reporter(neat.StatisticsReporter())
            self.population.add_reporter(neat.Checkpointer(
                5, filename_prefix=os.path.join(checkpoint_dir, "neat-checkpoint-")))

        try:
            winner = self.population.run(self.run_simulation, self.max_simulations)
            self.memory.save_best(winner)
        except (SuccessTermination, StagnationTermination) as stop:
            if isinstance(stop, SuccessTermination):
                print(f"\n[🏆] TARGET REACHED: Map Solved! Survival rate reached or exceeded {self.target_survival}%.")
            else:
                print(f"\n[!] Training terminated: All records have stagnated for more than "
                      f"{STAGNATION_GENERATIONS} generations.")
            self.memory.save_best()
            if self.HEADLESS:
                sys.exit(0)
        except (KeyboardInterrupt, UserQuit):
            # Ctrl+C or window closed: the only ways to stop an --infinite run.
            print("\n[!] Training stopped by user.")
            self.memory.save_best()

    def _inject_hall_of_fame(self, config):
        """On generation 0, replace the first genomes with Hall-of-Fame clones.

        Only done once: re-injecting every generation (hyper-elitism) destroys diversity,
        and NEAT's own ``elitism`` already preserves the best genomes between generations.
        """
        pop_keys = list(self.population.population.keys())
        for k, (_, elite_genome) in zip(pop_keys, self.memory.hall_of_fame):
            cloned = copy.deepcopy(elite_genome)
            cloned.key = k
            self.population.population[k] = cloned
        self.population.species.speciate(config, self.population.population, self.population.generation)
        return list(self.population.population.items())

    def run_simulation(self, genomes: List, config: neat.Config) -> None:
        """NEAT fitness function: simulate one generation and record its statistics."""
        self.handle_events()                  # events that arrived while NEAT bred this generation
        if self.memory.hall_of_fame and self.population.generation == 0:
            genomes = self._inject_hall_of_fame(config)
        gen = self.generation = self.population.generation + 1

        results, starts = [], []
        n_tracks = len(self.train_specs)
        for i, spec in enumerate(self.train_specs):
            self.current_episode = (i, n_tracks, spec)
            starts.append(self._episode_start(spec))
            results.append(self._run_episode(genomes, config, spec, starts[-1]))
        self.current_episode = None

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
        if self.reference is not None:
            self._drive_reference(config, gen, starts, results, best_i)

        self.memory.end_generation(gen, genomes, survived, best_avg_speed, peak_median)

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

    def _run_episode(self, genomes: List, config: neat.Config, spec: LoadedTrack, start: StartPose,
                     render: bool = True) -> EpisodeResult:
        """One episode on ``spec``, shown in the window / terminal unless ``render`` is False
        (held-out evaluation: nothing is drawn, the window only stays responsive)."""
        companions = []
        if not render:
            observer = None if self.HEADLESS else ProgressPump(self, f"Held-out test: {spec.name}")
        else:
            self._use_spec(spec)
            observer = TerminalDisplay(self) if self.HEADLESS else WindowDisplay(self)
            if not self.HEADLESS and self.reference is not None:
                companions = [self.reference]          # shown driving next to the population
        normalize = self.normalize_inputs
        return run_episode(genomes, config, spec, start, observer=observer, companions=companions,
                           input_scale=(1.0 / Car.SENSORS_DRAW_DISTANCE) if normalize else None,
                           tie_rng=self.rng if normalize else None)

    # ------------------------------------------------------------------
    # Random starts and held-out evaluation
    # ------------------------------------------------------------------

    def _episode_start(self, spec: LoadedTrack) -> StartPose:
        """Start pose of this generation's episode on ``spec``.

        With ``random_start``, the cars start SPAWN_BEHIND_PX behind a random checkpoint,
        heading along the road (from the previous checkpoint towards the next), and the
        checkpoint list is rotated so that one comes first. Falls back to the configured
        start if no clear pose is found.
        """
        cps = spec.checkpoints
        if not self.random_start or len(cps) < 3:
            return StartPose.of(spec)
        wall = spec.wall_pixels == 255
        n = len(cps)
        for _ in range(20):
            k = int(self.rng.integers(n))
            before, after = checkpoint_midpoint(cps[k - 1]), checkpoint_midpoint(cps[(k + 1) % n])
            if before == after:
                continue
            angle = heading_deg(before, after)
            cx, cy = spawn_behind(cps[k], angle, SPAWN_BEHIND_PX)
            if pose_is_clear(wall, cx, cy, angle, SPAWN_BEHIND_PX):
                return StartPose([cx - Car.CAR_SIZE_X / 2, cy - Car.CAR_SIZE_Y / 2], angle,
                                 list(cps[k:]) + list(cps[:k]))
        return StartPose.of(spec)

    def _drive_reference(self, config: neat.Config, gen: int, starts, results, best_i: int) -> None:
        """Drive the reference brain alone on each training track from this generation's start
        pose, next to the generation's fittest car (laps, survived)."""
        tracks = {}
        for spec, start, r in zip(self.train_specs, starts, results):
            ref = run_episode([(-1, copy.deepcopy(self.reference))], config, spec, start,
                              observer=None if self.HEADLESS else ProgressPump(self, f"Reference car: {spec.name}"))
            n_cp = max(1, len(spec.checkpoints))
            tracks[spec.key] = dict(
                name=spec.name,
                laps=float(ref.cp_index[0]) / n_cp, survived=bool(ref.alive[0]),
                best_laps=float(r.cp_index[best_i]) / n_cp, best_survived=bool(r.alive[best_i]),
                fitness=float(ref.fitness[0]) / spec.lap_scale,
                best_fitness=float(r.fitness[best_i]) / spec.lap_scale)
        self.last_reference = {"gen": gen, "tracks": tracks}
        if not self.HEADLESS:
            print(f"[reference, gen {gen}] " + "; ".join(
                f"{t['name']}: reference {t['laps']:.2f} laps{'' if t['survived'] else ' (crashed)'}, "
                f"best evolved {t['best_laps']:.2f}{'' if t['best_survived'] else ' (crashed)'}"
                for t in tracks.values()))

    def _evaluate(self, genomes: List, config: neat.Config, gen: int) -> None:
        """Drive the generation's top genomes on every held-out track (copies: fitness of
        the real genomes is untouched); store, log and print laps / survival."""
        ranked = sorted(genomes, key=lambda kg: kg[1].fitness if kg[1].fitness is not None else -math.inf,
                        reverse=True)[:EVAL_TOP_GENOMES]
        copies = [(k, copy.deepcopy(g)) for k, g in ranked]
        results = {}
        for spec in self.eval_specs:
            r = self._run_episode(copies, config, spec, StartPose.of(spec), render=False)
            laps = r.cp_index / max(1, len(spec.checkpoints))
            results[spec.key] = dict(name=spec.name, best_laps=float(laps.max()),
                                     median_laps=float(np.median(laps)),
                                     survival=float(r.alive.mean() * 100.0))
        self.last_eval = {"gen": gen, "tracks": results}

        self.memory.log_validation(gen, results, EVAL_TOP_GENOMES)
        if not self.HEADLESS:
            print(f"[held-out, gen {gen}] " + "; ".join(
                f"{res['name']}: best {res['best_laps']:.2f} laps, {res['survival']:.0f}% survived"
                for res in results.values()))

    # pragma: no cover
    def run(self) -> None:
        try:
            self.handle_events()
        except UserQuit:
            pygame.quit()
            return
        self.start_ai()
        pygame.quit()
