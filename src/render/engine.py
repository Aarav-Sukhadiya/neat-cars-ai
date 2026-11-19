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
import math
import os
import pickle
import sys
from itertools import count
from typing import List, Optional

import neat
import numpy as np
import pygame

from src.ai.episode import EpisodeResult, StartPose, run_episode
from src.render.camera import Camera
from src.render.car import Car
from src.render.displays import SIM_FPS, EventPump, TerminalDisplay, WindowDisplay
from src.render.minimap import Minimap
from src.render.stats_panel import StatsPanel
from src.tracks import TRACK_CONFIG_PATH, LoadedTrack, TrackCatalog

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
                 seed: Optional[int] = None, track_config_path: str = TRACK_CONFIG_PATH):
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
        # its own Hall of Fame. The classic setup keeps data/hall_of_fame/<track>.pkl.
        self.run_key = "+".join(train_keys) + ("__norm" if normalize_inputs else "")
        self.hall_of_fame_path = os.path.join(HALL_OF_FAME_DIR, f"{self.run_key}.pkl")

        if not self.HEADLESS:
            pygame.display.set_caption(self.title)
            self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        else:
            self.screen = None

        self.clock = pygame.time.Clock()
        # Camera + minimap per track: {track key: (Camera, Minimap)}.
        self._views = {spec.key: self._make_views(spec) for spec in self.train_specs + self.eval_specs}
        self._use_spec(primary)

        self.stats_panel = None if self.HEADLESS else StatsPanel(self.SIDEBAR_WIDTH, self.HEIGHT)

        self.hall_of_fame = self._load_hall_of_fame()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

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

    def _make_views(self, spec: LoadedTrack):
        """Camera and minimap for one track."""
        camera = Camera(self.WIDTH - self.SIDEBAR_WIDTH, self.HEIGHT, spec.width, spec.height)
        minimap = Minimap(self.SIDEBAR_WIDTH - 40, (self.SIDEBAR_WIDTH - 40) * (spec.height / spec.width),
                          spec.width, spec.height)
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
        gen = self.generation = self.population.generation + 1

        results = []
        n_tracks = len(self.train_specs)
        for i, spec in enumerate(self.train_specs):
            self.current_episode = (i, n_tracks, spec)
            results.append(self._run_episode(genomes, config, spec, self._episode_start(spec)))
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

    def _run_episode(self, genomes: List, config: neat.Config, spec: LoadedTrack, start: StartPose,
                     render: bool = True) -> EpisodeResult:
        """One episode on ``spec``, shown in the window / terminal unless ``render`` is False
        (held-out evaluation: nothing is drawn, the window only stays responsive)."""
        if not render:
            observer = None if self.HEADLESS else EventPump(self)
        else:
            self._use_spec(spec)
            observer = TerminalDisplay(self) if self.HEADLESS else WindowDisplay(self)
        normalize = self.normalize_inputs
        return run_episode(genomes, config, spec, start, observer=observer,
                           input_scale=(1.0 / Car.SENSORS_DRAW_DISTANCE) if normalize else None,
                           tie_rng=self.rng if normalize else None)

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

    def _episode_start(self, spec: LoadedTrack) -> StartPose:
        """Start pose of this generation's episode on ``spec``.

        With ``random_start``, the cars start RANDOM_START_BEHIND_PX behind a random
        checkpoint, heading along the road, and the checkpoint list is rotated so that one
        comes first. Falls back to the configured start if no clear pose is found.
        """
        cps = spec.checkpoints
        if not self.random_start or len(cps) < 3:
            return StartPose.of(spec)
        wall = spec.wall_pixels == 255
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
                return StartPose([cx - Car.CAR_SIZE_X / 2, cy - Car.CAR_SIZE_Y / 2], angle,
                                 list(cps[k:]) + list(cps[:k]))
        return StartPose.of(spec)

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
