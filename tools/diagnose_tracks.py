"""Follow every car on every track across several generations, to find track problems.

    python tools/diagnose_tracks.py                         # all tracks, 8 generations, pop_size cars
    python tools/diagnose_tracks.py 0 3 --generations 20    # tracks 0 and 3 only
    python tools/diagnose_tracks.py --pop 1024 --out data/diagnostics/quick

For each track a fresh NEAT population trains on that track alone (like
``python main.py --track N``; nothing is loaded from or saved to the Hall of Fame).
Every car's death is recorded: where, why (wall or starvation: no checkpoint for 300
frames), which checkpoint it was heading for, and how fast it was going.

Writes to ``--out`` (default ``data/diagnostics``):

* ``stats.json``: per track and generation: survival, deaths by cause, deaths in the
  first 5 frames, checkpoints crossed (median / 90th percentile / best), best laps,
  the checkpoints most cars die heading for, best fitness.
* ``<track key>.png``: the collision mask with checkpoints and the deaths of the last
  ``--map-generations`` generations (blue = wall, pink = starvation).

and prints one line per generation and a summary table at the end. A checkpoint that
collects a large share of the deaths generation after generation marks the problem spot.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import neat  # noqa: E402

from src.ai.episode import EpisodeObserver, StartPose, run_episode  # noqa: E402
from src.ai.vector_physics import STARVATION_FRAMES  # noqa: E402
from src.tracks import TRACK_CONFIG_PATH, TrackCatalog  # noqa: E402

NEAT_CONFIG_PATH = "config/neat_config.ini"
EARLY_FRAMES = 5          # deaths this early usually mean a bad start pose


class DeathRecorder(EpisodeObserver):
    """Records every car's death: ``(frame, x, y, cause, next checkpoint, crossed, speed)``."""

    def on_start(self, car_ai, track):
        self.vp = car_ai.vector_physics
        self.prev_alive = self.vp.alive.copy()
        self.deaths = []
        self.frame = 0

    def _collect(self, frame):
        vp = self.vp
        n_cp = len(vp.checkpoints) if vp.has_checkpoints else 1
        for i in np.flatnonzero(self.prev_alive & ~vp.alive):
            starved = vp.has_checkpoints and vp.frames_since_cp[i] > STARVATION_FRAMES
            crossed = int(vp.cp_index[i]) if vp.has_checkpoints else 0
            self.deaths.append((frame, float(vp.cx[i]), float(vp.cy[i]), "starve" if starved else "wall",
                                crossed % n_cp, crossed, float(vp.speed[i])))
        self.prev_alive = vp.alive.copy()

    def on_frame(self, frame):
        self.frame = frame.frame
        self._collect(frame.frame)

    def finish(self):
        self._collect(self.frame + 1)        # cars that died on the last, unobserved frame


def generation_stats(gen, track, result, deaths, secs):
    n_cp = max(1, len(track.checkpoints))
    crossed = result.cp_index
    causes = [d[3] for d in deaths]
    heading = np.bincount([d[4] for d in deaths], minlength=n_cp) if deaths else np.zeros(n_cp, dtype=int)
    return dict(
        gen=gen, secs=round(secs, 1), cars=len(crossed),
        survival=round(float(result.alive.mean()) * 100, 2),
        wall=causes.count("wall"), starve=causes.count("starve"),
        died_early=sum(1 for d in deaths if d[0] <= EARLY_FRAMES),
        cps_median=float(np.median(crossed)), cps_p90=float(np.percentile(crossed, 90)),
        cps_best=int(crossed.max()), laps_best=round(float(crossed.max()) / n_cp, 2),
        top_stalls=[(int(k), int(heading[k])) for k in np.argsort(heading)[::-1][:3] if heading[k]],
        best_fitness=float(result.fitness.max()),
    )


def diagnose_track(track, generations, pop_size, neat_config_path, log=print):
    """Train a fresh population on ``track``; return ``(per-generation stats, all deaths)``."""
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, neat_config_path)
    config.pop_size = pop_size
    stats, all_deaths = [], []

    def fitness(genomes, _config):
        t0 = time.time()
        rec = DeathRecorder()
        result = run_episode(genomes, _config, track, StartPose.of(track), observer=rec)
        rec.finish()
        s = generation_stats(len(stats) + 1, track, result, rec.deaths, time.time() - t0)
        stats.append(s)
        all_deaths.extend((s["gen"],) + d for d in rec.deaths)
        stall = s["top_stalls"][0] if s["top_stalls"] else (0, 0)
        log(f"  {track.key:18s} gen {s['gen']:3d}: survival {s['survival']:5.1f}%  wall {s['wall']:5d}  "
            f"starve {s['starve']:4d}  early {s['died_early']:4d}  checkpoints median {s['cps_median']:6.1f} "
            f"best {s['cps_best']:5d} ({s['laps_best']:.2f} laps)  most deaths before cp {stall[0]} "
            f"({stall[1]})  {s['secs']}s")

    neat.Population(config).run(fitness, generations)
    return stats, all_deaths


def death_map(track, deaths, path, last_generations):
    surf = track.track.mask_surface.copy()
    gens = sorted({d[0] for d in deaths})[-last_generations:]
    for i, cp in enumerate(track.checkpoints):
        pygame.draw.line(surf, (0, 200, 0) if i == 0 else (255, 165, 0), cp[:2], cp[2:], 3)
    for d in deaths:
        if d[0] in gens:
            pygame.draw.circle(surf, (255, 0, 255) if d[4] == "starve" else (0, 120, 255), (int(d[2]), int(d[3])), 6)
    scale = min(1.0, 1600 / max(surf.get_size()))
    size = (int(surf.get_width() * scale), int(surf.get_height() * scale))
    pygame.image.save(pygame.transform.smoothscale(surf, size) if scale < 1 else surf, path)


def summary_table(results) -> str:
    rows = ["track                 survival first->last  median cps  best laps  wall/starve  early  top stall"]
    for key, r in results.items():
        g = r["generations"]
        first, last = g[0], g[-1]
        stall = last["top_stalls"][0] if last["top_stalls"] else ("-", 0)
        rows.append(f"{r['id']:2d} {key:18s} {first['survival']:6.1f}% -> {last['survival']:5.1f}%  "
                    f"{last['cps_median']:10.1f}  {last['laps_best']:9.2f}  {last['wall']:5d}/{last['starve']:<5d}"
                    f"  {last['died_early']:5d}  cp {stall[0]} ({stall[1]} deaths)")
    return "\n".join(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tracks", type=int, nargs="*", help="track ids (default: all)")
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--pop", type=int, default=None, help="cars per generation (default: pop_size)")
    parser.add_argument("--out", default=os.path.join("data", "diagnostics"))
    parser.add_argument("--map-generations", type=int, default=3, help="generations shown on the death maps")
    parser.add_argument("--config", default=TRACK_CONFIG_PATH, help=argparse.SUPPRESS)
    parser.add_argument("--neat-config", default=NEAT_CONFIG_PATH, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    pygame.init()
    catalog = TrackCatalog(args.config)
    ids = args.tracks or range(len(catalog.keys))
    pop = args.pop or neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                         neat.DefaultStagnation, args.neat_config).pop_size
    os.makedirs(args.out, exist_ok=True)
    results = {}
    for i in ids:
        track = catalog.load(catalog.key_for(i))
        print(f"track {i}: {track.name} ({len(track.checkpoints)} checkpoints, {track.max_frames} frames, "
              f"{pop} cars, {args.generations} generations)", flush=True)
        stats, deaths = diagnose_track(track, args.generations, pop, args.neat_config,
                                       log=lambda line: print(line, flush=True))
        results[track.key] = dict(id=i, name=track.name, n_checkpoints=len(track.checkpoints),
                                  max_frames=track.max_frames, cars=pop, generations=stats)
        death_map(track, deaths, os.path.join(args.out, f"{track.key}.png"), args.map_generations)
        with open(os.path.join(args.out, "stats.json"), "w") as f:
            json.dump(results, f, indent=1)
    print()
    print(summary_table(results))
    print(f"\nStats and death maps (blue = wall, pink = starvation) in {args.out}/")


if __name__ == "__main__":
    main()
