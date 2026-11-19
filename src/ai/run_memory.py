"""A training run's memory: all-time records, when to stop, the Hall of Fame, and their files.

Everything lives under one data directory (``data/`` by default)::

    <data_dir>/hall_of_fame/<run key>.pkl    the run's top 16 distinct brains (atomic writes)
    <data_dir>/best_car_brain.pkl            the best brain when training ends
    <data_dir>/validation/<run key>.csv      held-out track results, one row per track and check

The run key names a training setup whose fitness values are comparable: the training
track keys joined by ``+`` (and ``__norm`` with normalised inputs).
"""

import copy
import csv
import os
import pickle
from typing import List, Optional

HALL_OF_FAME_SIZE = 16
STAGNATION_GENERATIONS = 50


class StagnationTermination(Exception):
    """Raised when no all-time record improved for STAGNATION_GENERATIONS generations."""


class SuccessTermination(Exception):
    """Raised when a generation's survival rate reaches the target survival."""


def atomic_pickle(obj, path: str) -> None:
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


def genome_signature(genome) -> str:
    """Identity of a brain for Hall-of-Fame de-duplication (enabled weights, 2 d.p.)."""
    return str([(c.key, round(c.weight, 2)) for c in genome.connections.values() if c.enabled])


class RunMemory:
    def __init__(self, run_key: str, data_dir: str = "data", target_survival: float = 0.0,
                 infinite: bool = False):
        """
        Args:
            run_key: names the training setup (see module docstring).
            data_dir: where every file of the run lives.
            target_survival: stop once a generation's survival rate (%) reaches this (0 = off).
            infinite: never stop for stagnation.
        """
        self.run_key = run_key
        self.data_dir = data_dir
        self.target_survival = target_survival
        self.infinite = infinite

        self.hall_of_fame_path = os.path.join(data_dir, "hall_of_fame", f"{run_key}.pkl")
        self.legacy_hall_of_fame_path = os.path.join(data_dir, "hall_of_fame.pkl")  # old shared format
        self.best_brain_path = os.path.join(data_dir, "best_car_brain.pkl")
        self.validation_path = os.path.join(data_dir, "validation", f"{run_key}.csv")

        # All-time records: (value, generation).
        self.best_fitness = (0.0, 0)
        self.best_median = (0.0, 0)
        self.survival_rate = (0.0, 0)
        self.avg_speed = (0.0, 0)
        self.prev_gen: Optional[dict] = None      # the last finished generation's stats
        self.history: List[dict] = []             # every finished generation's stats, in order

        self.hall_of_fame: List[tuple] = self._load_hall_of_fame()   # [(fitness, genome)], best first

    # ------------------------------------------------------------------
    # Hall of Fame
    # ------------------------------------------------------------------

    def _load_hall_of_fame(self) -> list:
        """A file that can't be unpickled is moved aside to ``<path>.corrupt`` (instead of
        being overwritten by the next generation)."""
        path = self.hall_of_fame_path
        try:
            with open(path, "rb") as f:
                hall_of_fame = pickle.load(f)
        except FileNotFoundError:
            print(f"No Hall of Fame for '{self.run_key}' ({path}). Starting fresh.")
            if os.path.exists(self.legacy_hall_of_fame_path):
                print(f"  Note: '{self.legacy_hall_of_fame_path}' (old shared format) is not loaded. "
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

    def update_hall_of_fame(self, genomes) -> None:
        """Keep the top HALL_OF_FAME_SIZE distinct brains ever seen, and save them.

        Candidates are sorted by fitness (stable: older entries win ties) and only the
        genomes that actually make the cut are deep-copied.
        """
        candidates = list(self.hall_of_fame)
        new_ids = set()
        for _, g in genomes:
            if g.fitness is not None:
                candidates.append((g.fitness, g))
                new_ids.add(id(g))

        unique = {}
        for fit, g in sorted(candidates, key=lambda x: x[0], reverse=True):
            signature = genome_signature(g)
            if signature not in unique:
                unique[signature] = (fit, g)
            if len(unique) >= HALL_OF_FAME_SIZE:
                break

        old_ids = {id(g) for _, g in self.hall_of_fame}
        self.hall_of_fame = [
            (fit, copy.deepcopy(g) if id(g) in new_ids and id(g) not in old_ids else g)
            for fit, g in unique.values()
        ]

        try:
            os.makedirs(os.path.dirname(self.hall_of_fame_path), exist_ok=True)
            atomic_pickle(self.hall_of_fame, self.hall_of_fame_path)
        except OSError as e:
            print(f"Warning: could not save Hall of Fame: {e}")

    def save_best(self, genome=None) -> None:
        """Save ``genome`` (default: the Hall of Fame's best, if any) as the best brain."""
        if genome is None:
            if not self.hall_of_fame:
                return
            genome = self.hall_of_fame[0][1]
        os.makedirs(os.path.dirname(self.best_brain_path) or ".", exist_ok=True)
        atomic_pickle(genome, self.best_brain_path)
        print(f"Saved best genome to '{self.best_brain_path}'!")

    # ------------------------------------------------------------------
    # End of a generation
    # ------------------------------------------------------------------

    def end_generation(self, gen: int, genomes: List, survived, best_avg_speed: float,
                       peak_median: float) -> None:
        """Update the records and the Hall of Fame, then decide whether to stop.

        Args:
            survived: per-genome bool, survived the timer (on every training track).
            best_avg_speed: average speed (px/s) of the generation's fittest genome.
            peak_median: peak median fitness during the generation.

        Raises:
            SuccessTermination: survival reached ``target_survival``.
            StagnationTermination: no fitness / median / survival record for
                STAGNATION_GENERATIONS generations (unless ``infinite``).
        """
        n_cars = len(genomes)
        survivors = [g for (_, g), alive in zip(genomes, survived) if alive]
        survival_rate = (len(survivors) / n_cars) * 100.0 if n_cars else 0.0

        # Median record uses the whole pack (so 2 lucky survivors can't skew it).
        if peak_median > self.best_median[0]:
            self.best_median = (peak_median, gen)
        if best_avg_speed > self.avg_speed[0]:
            self.avg_speed = (best_avg_speed, gen)

        # Best fitness and survival records require surviving the full timer.
        best_survivor_fit = 0.0
        if survivors:
            best_survivor_fit = max([g.fitness for g in survivors if g.fitness is not None] + [0.0])
            if best_survivor_fit > self.best_fitness[0]:
                self.best_fitness = (best_survivor_fit, gen)
            if survival_rate > self.survival_rate[0]:
                self.survival_rate = (survival_rate, gen)

        fits = [g.fitness for _, g in genomes if g.fitness is not None]
        self.prev_gen = {
            'gen': gen,
            'best_fitness': best_survivor_fit,              # best car that survived the timer
            'top_fitness': max(fits, default=0.0),         # best car, crashed or not
            'median_fitness': peak_median,
            'survival_rate': survival_rate,
            'avg_speed': best_avg_speed,
        }
        self.history.append(dict(self.prev_gen))

        self.update_hall_of_fame(genomes)

        if self.target_survival > 0 and survival_rate >= self.target_survival:
            raise SuccessTermination()
        stale = all(gen - record[1] > STAGNATION_GENERATIONS
                    for record in (self.best_fitness, self.best_median, self.survival_rate))
        if not self.infinite and stale:
            raise StagnationTermination()

    # ------------------------------------------------------------------
    # Held-out evaluation log
    # ------------------------------------------------------------------

    def log_validation(self, gen: int, results: dict, top_n: int) -> None:
        """Append one row per held-out track: ``{track key: {best_laps, median_laps, survival}}``."""
        os.makedirs(os.path.dirname(self.validation_path), exist_ok=True)
        new_file = not os.path.exists(self.validation_path)
        with open(self.validation_path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["generation", "track", f"best_laps_top{top_n}",
                                 f"median_laps_top{top_n}", "survival_pct"])
            for key, res in results.items():
                writer.writerow([gen, key, f"{res['best_laps']:.3f}", f"{res['median_laps']:.3f}",
                                 f"{res['survival']:.1f}"])
