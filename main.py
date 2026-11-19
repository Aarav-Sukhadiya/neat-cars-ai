"""Train NEAT cars. See README.md / docs/ for details.

    python main.py [--track ID | --tracks IDS] [--headless | --visual] [--infinite]
                   [--target-survival PCT] [--eval-tracks IDS [--eval-every N]]
                   [--normalize-inputs] [--random-start] [--seed N] [--reference-brain PKL]
                   [--pop N] [--generations N]

Generalisation example: train on the generated tracks, watch two held-out tracks:

    python main.py --headless --tracks 4,5,6,7,8 --eval-tracks 0,9 --normalize-inputs --random-start
"""

import argparse
import sys

from src.render.engine import Engine
from src.tracks import track_help

NEAT_CONFIG_PATH = "config/neat_config.ini"
ENABLE_NEAT_REPORTERS = True   # neat-python stdout stats + checkpoints (GUI mode only)
MAX_SIMULATIONS = 1000         # generation limit (ignored with --infinite)


def _track_help() -> str:
    return track_help(fallback="Track ID to load")


def _id_list(text: str) -> list:
    """'4,5, 6' -> [4, 5, 6]."""
    try:
        ids = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated track ids, got {text!r}")
    if not ids:
        raise argparse.ArgumentTypeError("expected at least one track id")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NEAT Cars AI Simulation.")
    tracks = parser.add_mutually_exclusive_group()
    tracks.add_argument('--track', type=int, default=None,
                        help=_track_help() + " (default: current_track in track_config.json)")
    tracks.add_argument('--tracks', type=_id_list, default=None, metavar="IDS",
                        help="Train on several tracks every generation, e.g. 4,5,6. Fitness is roughly "
                             "the laps completed on the brain's worst track.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--headless', action='store_true', help="Run without a GUI (much faster).")
    mode.add_argument('--visual', action='store_false', dest='headless', help="Run with the PyGame GUI (default).")
    parser.add_argument('--infinite', action='store_true',
                        help="Train with no generation limit and no stagnation termination.")
    parser.add_argument('--target-survival', type=float, default=0.0,
                        help="Stop once a generation's survival rate reaches this percentage.")
    parser.add_argument('--eval-tracks', type=_id_list, default=None, metavar="IDS",
                        help="Held-out tracks: every --eval-every generations the top 16 genomes drive "
                             "them (never used for fitness). Logged to data/validation/.")
    parser.add_argument('--eval-every', type=int, default=5, metavar="N",
                        help="Generations between held-out evaluations (default 5).")
    parser.add_argument('--normalize-inputs', action='store_true',
                        help="Feed sensor distance / 1920 to the networks and break output ties at "
                             "random (own Hall of Fame; existing brains are not compatible).")
    parser.add_argument('--random-start', action='store_true',
                        help="Each generation, start behind a random checkpoint of each track.")
    parser.add_argument('--reference-brain', default=None, metavar="PKL",
                        help="Drive this brain (e.g. data/edited/fixed_brain.pkl) every generation, unchanged, "
                             "on each training track as a fixed yardstick next to the best evolved car.")
    parser.add_argument('--seed', type=int, default=None,
                        help="Seed for --random-start and tie-breaking.")
    parser.add_argument('--pop', type=int, default=None, metavar="N",
                        help="Cars per generation (default: pop_size in config/neat_config.ini).")
    parser.add_argument('--generations', type=int, default=MAX_SIMULATIONS, metavar="N",
                        help=f"Generation limit (default {MAX_SIMULATIONS}; ignored with --infinite).")
    args = parser.parse_args()
    if args.eval_every < 1:
        parser.error("--eval-every must be at least 1")
    if args.pop is not None and args.pop < 2:
        parser.error("--pop must be at least 2")
    if args.generations < 1:
        parser.error("--generations must be at least 1")

    try:
        engine = Engine(NEAT_CONFIG_PATH, ENABLE_NEAT_REPORTERS, args.generations, headless=args.headless,
                        track_id=args.track, infinite=args.infinite, target_survival=args.target_survival,
                        train_track_ids=args.tracks, eval_track_ids=args.eval_tracks,
                        eval_every=args.eval_every, normalize_inputs=args.normalize_inputs,
                        random_start=args.random_start, seed=args.seed, reference_brain=args.reference_brain,
                        pop_size=args.pop)
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(f"Error: {e}")
    engine.run()


if __name__ == "__main__":
    main()
