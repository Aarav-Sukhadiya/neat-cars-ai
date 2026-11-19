"""Hand-design and tune a FIXED brain (one that never evolves), e.g. for --reference-brain.

    python tools/tune_brain.py --out data/edited/fixed_brain.pkl                    # from the hand design
    python tools/tune_brain.py --start data/edited/fixed_brain.pkl --mode fast \\
        --out data/edited/fast_brain.pkl                                            # tune for speed

The brain is 7 sensors -> 4 actions with no hidden nodes (z = bias + sum(w * distance);
the car takes the largest output). The hand design steers towards the side with more
room, accelerates when the road ahead is clear and brakes near walls. Weights are
searched in "per 1000 px" units (w = p / 1000) so the outputs stay in tanh's
unsaturated range. Tuning: an evolution strategy drives POP candidate weight sets at once
on every chosen track, keeps the best, and repeats ITERATIONS times. The best brain so
far is saved to --out after every iteration.

Scores, per track (higher is better):

* ``safe``: finish a lap (1) + survive the timer (0.5) + 0.02 per lap up to 5 laps.
* ``fast``: finish a lap (1) + survive the timer (1.5) + 0.1 per lap up to 20 laps, so
  surviving 15 laps (4.0) > surviving 5 laps (3.0) > 15 laps then a crash (2.5).
"""

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import neat  # noqa: E402

from src.ai.brain import load_brain  # noqa: E402
from src.ai.episode import StartPose, run_episode  # noqa: E402
from src.ai.run_memory import atomic_pickle  # noqa: E402
from src.tracks import TRACK_CONFIG_PATH, TrackCatalog  # noqa: E402

NEAT_CONFIG_PATH = "config/neat_config.ini"
N_IN, N_OUT = 7, 4

# Hand design. Rows: left, right, accel, brake. Columns: sensors -90 (right) .. +90 (left).
HAND_W = np.array([
    #  -90   -45   -20    0    +20   +45   +90
    [-0.3, -1.0, -1.0,  0.0,  1.0,  1.0,  0.3],   # left: room on the left minus room on the right
    [ 0.3,  1.0,  1.0,  0.0, -1.0, -1.0, -0.3],   # right: mirror image
    [ 0.0,  0.0,  0.0,  1.0,  0.0,  0.0,  0.0],   # accel: road straight ahead
    [ 0.0,  0.0,  0.0, -1.0,  0.0,  0.0,  0.0],   # brake: wall close ahead
])
HAND_B = np.array([0.0, 0.0, -0.45, 0.12])        # accelerate only beyond ~450 px; brake under ~120 px
HAND_THETA = np.concatenate([HAND_W.ravel(), HAND_B])

SCORES = {
    "safe": dict(alive=0.5, per_lap=0.02, lap_cap=5.0),
    "fast": dict(alive=1.5, per_lap=0.1, lap_cap=20.0),
}


class BrainCodec:
    """theta (28 weights in per-1000-px units + 4 biases) <-> a 7 -> 4 neat genome."""

    def __init__(self, config: neat.Config):
        size = config.pop_size
        config.pop_size = 2                                  # also sets up neat's innovation tracker
        self.template = next(iter(neat.Population(config).population.values()))
        config.pop_size = size
        assert sorted(self.template.nodes) == list(range(N_OUT)), "neat_config must have num_hidden = 0"

    def genome(self, theta, key=0):
        g = copy.deepcopy(self.template)
        g.key = key
        W, B = np.asarray(theta[:N_IN * N_OUT]).reshape(N_OUT, N_IN), theta[N_IN * N_OUT:]
        for o in range(N_OUT):
            g.nodes[o].bias = float(B[o])
            g.nodes[o].response = 1.0
            for i in range(N_IN):
                c = g.connections[(-(i + 1), o)]
                c.weight, c.enabled = float(W[o, i]) / 1000.0, True
        g.fitness = None
        return g

    @staticmethod
    def theta(genome):
        """theta of a brain made by this tool (7 -> 4, no hidden nodes)."""
        W = np.zeros((N_OUT, N_IN))
        for (a, b), c in genome.connections.items():
            if a < 0 and 0 <= b < N_OUT and c.enabled:
                W[b, -a - 1] = c.weight * 1000.0
        return np.concatenate([W.ravel(), [genome.nodes[o].bias for o in range(N_OUT)]])


def evaluate(thetas, codec, config, tracks):
    """Per track: laps and survived, one entry per candidate."""
    genomes = [(i, codec.genome(t, i)) for i, t in enumerate(thetas)]
    out = {}
    for t in tracks:                                       # (episodes only overwrite genome.fitness)
        r = run_episode(genomes, config, t, StartPose.of(t))
        out[t.key] = dict(laps=r.cp_index / max(1, len(t.checkpoints)), alive=r.alive.astype(float))
    return out


def score(res, mode: str):
    w = SCORES[mode]
    s = 0.0
    for r in res.values():
        s = s + np.minimum(r["laps"], 1.0) + w["alive"] * r["alive"] + w["per_lap"] * np.minimum(r["laps"], w["lap_cap"])
    return s


def tune(tracks, config, start, mode, iterations, pop, out, rng, log=print):
    codec = BrainCodec(config)
    mean, sigma = start.copy(), np.full_like(start, 0.5)
    best_theta, best_score = start.copy(), -np.inf
    n_elite = max(2, pop // 16)
    history = []
    for it in range(iterations):
        t0 = time.time()
        thetas = mean + sigma * rng.standard_normal((pop, len(mean)))
        thetas[0] = mean
        thetas[1 % pop] = best_theta
        if it == 0:
            thetas[2 % pop] = start
        res = evaluate(thetas, codec, config, tracks)
        s = score(res, mode)
        order = np.argsort(-s)
        if s[order[0]] > best_score:
            best_score, best_theta = float(s[order[0]]), thetas[order[0]].copy()
            atomic_pickle(codec.genome(best_theta), out)
        elite = thetas[order[:n_elite]]
        w = np.log(n_elite + 0.5) - np.log(np.arange(1, n_elite + 1))
        w /= w.sum()
        mean = w @ elite
        sigma = np.maximum(0.05, np.sqrt(w @ (elite - mean) ** 2))
        b = order[0]
        laps = {k: round(float(v["laps"][b]), 2) for k, v in res.items()}
        survived = sum(int(v["alive"][b]) for v in res.values())
        history.append(dict(iteration=it, score=float(s[b]), best=best_score, survived=survived, laps=laps,
                            secs=round(time.time() - t0, 1)))
        log(f"iteration {it:3d}: score {s[b]:.2f} (best {best_score:.2f})  survived {survived}/{len(tracks)}  "
            f"laps {laps}  {history[-1]['secs']}s")
    return best_theta, history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True, help="where to save the brain (.pkl)")
    parser.add_argument("--start", help="brain to start from (made by this tool); default: the hand design")
    parser.add_argument("--mode", choices=sorted(SCORES), default="safe")
    parser.add_argument("--tracks", type=lambda s: [int(x) for x in s.split(",")], default=None,
                        help="track ids, e.g. 0,1,4 (default: all)")
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--pop", type=int, default=512, help="candidates driven per iteration")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", default=TRACK_CONFIG_PATH, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.start and os.path.abspath(args.start) == os.path.abspath(args.out):
        raise SystemExit("--out must differ from --start (the starting brain is never overwritten).")

    pygame.init()
    catalog = TrackCatalog(args.config)
    ids = args.tracks if args.tracks is not None else range(len(catalog.keys))
    tracks = [catalog.load(catalog.key_for(i)) for i in ids]
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG_PATH)
    start = BrainCodec.theta(load_brain(args.start)[0]) if args.start else HAND_THETA
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"Tuning a fixed brain ({args.mode}) on {len(tracks)} tracks, {args.pop} candidates x "
          f"{args.iterations} iterations -> {args.out}", flush=True)
    _, history = tune(tracks, config, start, args.mode, args.iterations, args.pop, args.out,
                      np.random.default_rng(args.seed), log=lambda line: print(line, flush=True))
    with open(os.path.splitext(args.out)[0] + "_history.json", "w") as f:
        json.dump(history, f, indent=1)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
