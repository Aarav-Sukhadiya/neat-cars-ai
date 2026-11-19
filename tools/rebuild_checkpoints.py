"""Rebuild a track's checkpoints from its image: trace the road's centreline from the start
pose all the way round, and lay a wall-to-wall checkpoint across it every SPACING px.

    python tools/rebuild_checkpoints.py 3                      # rebuild track 3
    python tools/rebuild_checkpoints.py 3 --dry-run --preview /tmp/t3.png

For simple closed loops (no crossings, no obstacles in the road): the tracer follows the
road by re-centring between its two edges, so at an intersection it can take the wrong
branch. The new checkpoints are only written if the traced loop covers at least
MIN_COVERAGE of the road (so no stretch is skipped) and the track then passes
``tools/validate_track.py`` without errors. The old file is kept as ``<file>.bak``.
The start pose is not changed: checkpoint 0 is laid FIRST_AT px ahead of it.
"""

import argparse
import json
import os
import shutil
import sys

import pygame

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.track_geometry import checkpoints_around_loop, resample_loop, trace_loop  # noqa: E402
from src.tracks import TRACK_CONFIG_PATH, TrackCatalog, register_track  # noqa: E402

STEP = 5.0           # px between centreline samples
SPACING = 150.0      # px of centreline between checkpoints
FIRST_AT = 150.0     # px from the start pose to checkpoint 0
MIN_COVERAGE = 0.95  # share of the road the traced loop must run along


def road_coverage(road, centreline) -> float:
    """Share of road pixels within the road's widest half width of the traced centreline."""
    from src.track_geometry import loop_normals, ray_to_road_edge
    normals = loop_normals(centreline)
    half = max(ray_to_road_edge(road, x, y, nx, ny, 400) + ray_to_road_edge(road, x, y, -nx, -ny, 400)
               for (x, y), (nx, ny) in zip(centreline[::10], normals[::10])) / 2
    h, w = road.shape
    band = pygame.Surface((w, h))
    band.fill((0, 0, 0))
    pygame.draw.lines(band, (255, 255, 255), True, [tuple(p) for p in centreline], int(2 * half + 6))
    for p in centreline[::4]:                       # round the joints
        pygame.draw.circle(band, (255, 255, 255), (int(p[0]), int(p[1])), int(half + 3))
    covered = pygame.surfarray.array2d(band).T != 0
    return float((road & covered).sum() / max(1, road.sum()))


def rebuild(track, spacing: float = SPACING):
    """``(checkpoints, centreline, loop length)`` for a loaded track."""
    road = track.wall_pixels == 0
    centreline, length = resample_loop(trace_loop(road, track.start_centre, track.start_angle, STEP), STEP)
    return checkpoints_around_loop(centreline, road, STEP, spacing, FIRST_AT), centreline, length


def save_preview(track, checkpoints, centreline, path):
    surf = track.track.surface.copy()
    pygame.draw.lines(surf, (0, 160, 255), True, [tuple(p) for p in centreline], 2)
    for i, cp in enumerate(checkpoints):
        pygame.draw.line(surf, (0, 200, 0) if i == 0 else (255, 120, 0), cp[:2], cp[2:], 4)
    pygame.draw.circle(surf, (255, 0, 255), [int(v) for v in track.start_centre], 10)
    pygame.image.save(surf, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("track", type=int, help="track id (see python main.py --help)")
    parser.add_argument("--spacing", type=float, default=SPACING, help="px between checkpoints (default 150)")
    parser.add_argument("--dry-run", action="store_true", help="don't write anything")
    parser.add_argument("--preview", metavar="PNG", help="save an image of the new checkpoints")
    parser.add_argument("--config", default=TRACK_CONFIG_PATH, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    validate_track = _load_validator()
    pygame.init()
    catalog = TrackCatalog(args.config)
    key = catalog.key_for(args.track)
    track = catalog.load(key)
    try:
        checkpoints, centreline, length = rebuild(track, args.spacing)
    except ValueError as e:
        raise SystemExit(f"Could not trace track {args.track} ({key}): {e}")
    coverage = road_coverage(track.wall_pixels == 0, centreline)
    print(f"Track {args.track} ({key}): road loop {length:.0f} px, covering {coverage:.0%} of the road "
          f"-> {len(checkpoints)} checkpoints (was {len(track.checkpoints)}).")
    if args.preview:
        save_preview(track, checkpoints, centreline, args.preview)
        print(f"Preview: {args.preview}")

    if coverage < MIN_COVERAGE:
        raise SystemExit(f"Not written: the traced loop skips {1 - coverage:.0%} of the road "
                         f"(an intersection or a branch?). Place this track's checkpoints by hand "
                         f"with tools/manual_checkpoint_tool.py.")

    path = track.checkpoints_path or os.path.join("data", "tracks", f"{key}.json")
    tmp = path + ".new"
    with open(tmp, "w") as f:
        json.dump(checkpoints, f, indent=4)
    try:
        notes = []
        errors, warnings = validate_track.validate(key, dict(catalog.entries[key], checkpoints=tmp), notes)
        for line in [f"ERROR: {e}" for e in errors] + [f"warn:  {w}" for w in warnings] + [f"note:  {n}" for n in notes]:
            print(f"    {line}")
        if errors:
            raise SystemExit("Not written: the rebuilt track fails validation.")
        if args.dry_run:
            print("Dry run: nothing written.")
            return
        if os.path.exists(path):
            shutil.copyfile(path, path + ".bak")
            print(f"Old checkpoints kept as {path}.bak")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    if not track.checkpoints_path:
        register_track(key, {"checkpoints": path}, config_path=args.config)
    print(f"Wrote {len(checkpoints)} checkpoints to {path}.")


def _load_validator():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "validate_track", os.path.join(os.path.dirname(os.path.abspath(__file__)), "validate_track.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    main()
