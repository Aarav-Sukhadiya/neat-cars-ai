"""Inspect and hand-edit a trained brain's weights, then test-drive it.

    python tools/edit_brain.py list data/best_car_brain.pkl
    python tools/edit_brain.py list data/hall_of_fame/super_hard.pkl --index 2
    python tools/edit_brain.py set data/best_car_brain.pkl --out data/edited/brain.pkl \\
        --weight s0 left 2.5 --disable s-90 brake --bias accelerate 0.3
    python tools/edit_brain.py drive data/edited/brain.pkl --track 2

A brain file is either one genome (``data/best_car_brain.pkl``) or a Hall of Fame
(a list of ``(fitness, genome)``, best first); ``--index`` picks the entry.

Nodes can be named: sensors ``s-90 s-45 s-20 s0 s20 s45 s90`` (inputs -1..-7, the
ray angle relative to the heading), actions ``left right accelerate brake`` (outputs
0..3), or any node by its number (hidden nodes have no name).

``set`` only changes connections and nodes that already exist (adding a connection could
create a cycle the feed-forward network can't run) and always writes to ``--out``,
never over the input file. ``drive`` runs the brain alone on a track and reports how
far it got and how it ended. Its fitness is the same as in training.
"""

import argparse
import copy
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.render.car import Car  # noqa: E402

NEAT_CONFIG_PATH = "config/neat_config.ini"
ACTIONS = ["left", "right", "accelerate", "brake"]
SENSORS = [f"s{a}" for a in Car.SENSOR_ANGLES]          # input -1 is SENSOR_ANGLES[0], ...
WEIGHT_RANGE = (-30.0, 30.0)                            # weight_min/max_value in neat_config.ini


def node_name(key: int) -> str:
    if key < 0 and -key <= len(SENSORS):
        return SENSORS[-key - 1]
    if 0 <= key < len(ACTIONS):
        return ACTIONS[key]
    return f"hidden{key}"


def node_key(name: str) -> int:
    name = name.strip().lower()
    if name in SENSORS:
        return -(SENSORS.index(name) + 1)
    if name in ACTIONS:
        return ACTIONS.index(name)
    if name.startswith("hidden"):
        name = name[len("hidden"):]
    try:
        return int(name)
    except ValueError:
        raise SystemExit(f"Unknown node '{name}'. Use {', '.join(SENSORS + ACTIONS)} or a node number.")


def load_brain(path: str, index: int = 0):
    """``(genome, fitness)`` from a single-genome file or a Hall-of-Fame list."""
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, list):
        if not 0 <= index < len(obj):
            raise SystemExit(f"'{path}' has {len(obj)} entries; --index must be 0-{len(obj) - 1}.")
        fitness, genome = obj[index]
        return genome, fitness
    return obj, obj.fitness


def describe(genome) -> str:
    lines = [f"genome {genome.key}  fitness {genome.fitness}",
             f"{'connection':28s} {'weight':>8s}  enabled"]
    for (a, b), c in sorted(genome.connections.items()):
        lines.append(f"{node_name(a) + ' -> ' + node_name(b):28s} {c.weight:8.3f}  {'yes' if c.enabled else 'no'}")
    lines.append(f"{'node':28s} {'bias':>8s}  activation")
    for k, n in sorted(genome.nodes.items()):
        lines.append(f"{node_name(k):28s} {n.bias:8.3f}  {n.activation}")
    return "\n".join(lines)


def _connection(genome, a: str, b: str):
    key = (node_key(a), node_key(b))
    if key not in genome.connections:
        raise SystemExit(f"No connection {node_name(key[0])} -> {node_name(key[1])} in this brain "
                         f"(only existing connections can be edited; see 'list').")
    return genome.connections[key]


def apply_edits(genome, weights=(), enable=(), disable=(), biases=()):
    """Return an edited copy of ``genome``. Each edit names nodes like the CLI does."""
    g = copy.deepcopy(genome)
    for a, b, value in weights:
        value = float(value)
        if not WEIGHT_RANGE[0] <= value <= WEIGHT_RANGE[1]:
            raise SystemExit(f"Weight {value} is outside {WEIGHT_RANGE} (neat_config.ini limits).")
        _connection(g, a, b).weight = value
    for a, b in enable:
        _connection(g, a, b).enabled = True
    for a, b in disable:
        _connection(g, a, b).enabled = False
    for name, value in biases:
        key = node_key(name)
        if key not in g.nodes:
            raise SystemExit(f"Node {name} has no bias (inputs have none).")
        g.nodes[key].bias = float(value)
    g.fitness = None          # no longer the trained brain's score
    return g


def drive(genome, track_id: int, frames: int = None):
    """Drive the brain alone on a track; return a dict describing the run."""
    import neat
    import pygame
    from src.ai.episode import EpisodeObserver, run_episode
    from src.ai.vector_physics import STARVATION_FRAMES
    from src.tracks import TrackCatalog

    pygame.init()
    catalog = TrackCatalog()
    track = catalog.load(catalog.key_for(track_id))
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG_PATH)

    class Watch(EpisodeObserver):
        def on_start(self, car_ai, t):
            self.vp, self.last = car_ai.vector_physics, 0

        def on_frame(self, frame):
            self.last = frame.frame

    watch = Watch()
    r = run_episode([(0, copy.deepcopy(genome))], config, track, max_frames=frames, observer=watch)
    vp, n_cp = watch.vp, max(1, len(track.checkpoints))
    if r.alive[0]:
        ending = "survived the timer"
    elif vp.has_checkpoints and vp.frames_since_cp[0] > STARVATION_FRAMES:
        ending = "starved (no checkpoint for 300 frames)"
    else:
        ending = "hit a wall"
    return dict(track=track.name, ending=ending, frames=int(r.frames_alive[0]),
                checkpoints=int(r.cp_index[0]), laps=round(int(r.cp_index[0]) / n_cp, 2),
                fitness=round(float(r.fitness[0]), 1),
                position=(round(float(vp.cx[0])), round(float(vp.cy[0]))),
                avg_speed=round(float(r.driven_distance[0]) / max(1, int(r.frames_alive[0])), 1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("list", "set", "drive"):
        p = sub.add_parser(name)
        p.add_argument("brain", help="brain .pkl (one genome, or a Hall of Fame list)")
        p.add_argument("--index", type=int, default=0, help="Hall-of-Fame entry (0 = best)")
    p = sub.choices["set"]
    p.add_argument("--out", required=True, help="where to write the edited brain (never the input file)")
    p.add_argument("--weight", nargs=3, action="append", default=[], metavar=("FROM", "TO", "VALUE"))
    p.add_argument("--enable", nargs=2, action="append", default=[], metavar=("FROM", "TO"))
    p.add_argument("--disable", nargs=2, action="append", default=[], metavar=("FROM", "TO"))
    p.add_argument("--bias", nargs=2, action="append", default=[], metavar=("NODE", "VALUE"))
    p.add_argument("--drive", type=int, metavar="TRACK", help="also drive the original and edited brain on this track")
    p = sub.choices["drive"]
    p.add_argument("--track", type=int, required=True)
    p.add_argument("--frames", type=int, default=None, help="episode length (default: the track's max_frames)")
    args = parser.parse_args(argv)

    genome, _ = load_brain(args.brain, args.index)
    if args.cmd == "list":
        print(describe(genome))
    elif args.cmd == "drive":
        print(drive(genome, args.track, args.frames))
    else:
        if os.path.abspath(args.out) == os.path.abspath(args.brain):
            raise SystemExit("--out must be a new file; the original brain is never overwritten.")
        if not (args.weight or args.enable or args.disable or args.bias):
            raise SystemExit("Nothing to change: give --weight, --enable, --disable or --bias.")
        edited = apply_edits(genome, args.weight, args.enable, args.disable, args.bias)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "wb") as f:
            pickle.dump(edited, f)
        print(f"Wrote edited brain to {args.out}")
        print(describe(edited))
        if args.drive is not None:
            print("original:", drive(genome, args.drive))
            print("edited:  ", drive(edited, args.drive))


if __name__ == "__main__":
    main()
