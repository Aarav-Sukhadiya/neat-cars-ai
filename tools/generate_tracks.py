"""Procedurally generate closed-loop training tracks.

    python tools/generate_tracks.py                       # 6 tracks: 2 easy, 2 medium, 2 hard
    python tools/generate_tracks.py --count 9 --seed 100  # more, reproducibly
    python tools/generate_tracks.py --difficulty hard --count 3 --no-register

Each track is a random smooth loop: a circle whose radius is perturbed by a random
Fourier series (harmonics 2..kmax, amplitude falling as 1/k), stretched, rotated and
randomly driven clockwise or counter-clockwise, rendered as black road on white
walls. Harder presets add the skills that brains trained on one track lack:

* **varying road width** (narrow sections), and
* **round obstacles** in the road, each leaving a gap of at least ``MIN_GAP_PX`` on
  one side (the other side may be blocked).

A candidate is only kept if every bend is drivable (radius of curvature never below
the preset minimum; cars turn 10 deg/frame, i.e. a ~57 px radius at minimum speed),
separate parts of the road stay at least ``MIN_WALL_PX`` apart, the road stays inside
the image, and a *guide line* (the centreline, swerving through each obstacle's gap)
keeps the whole car clear of every wall and obstacle with no bend tighter than
``MIN_GUIDE_RADIUS``. The guide is returned for tests (a simple driver following it
completes a lap through the real physics); it is not drawn.

Checkpoints are laid wall to wall across the road every ``CHECKPOINT_SPACING`` px of
centreline (ignoring obstacles), starting a little ahead of the spawn point, which
sits on the centreline heading along the road. Writes ``assets/tracks/<key>.png`` and
``data/tracks/<key>.json`` and (unless ``--no-register``) adds/updates ``<key>`` in
config/track_config.json. Run ``tools/validate_track.py`` afterwards.
"""

import argparse
import json
import math
import os
import struct
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.track_config import register_track  # noqa: E402

STEP = 5.0                   # px between centreline samples
CHECKPOINT_SPACING = 150.0   # px of centreline between checkpoints
FIRST_CHECKPOINT_AT = 150.0  # px ahead of the spawn point
MIN_WALL_PX = 60             # minimum wall thickness between separate road sections
MARGIN_PX = 80               # minimum wall between road and image border
MIN_GAP_PX = 75              # free width beside every obstacle (car is 30 px wide)
CAR_CLEARANCE_PX = 24        # guide line must keep this radius around the car centre free
MIN_GUIDE_RADIUS = 80.0      # tightest bend on the guide line (car turns ~57 px radius)
OBSTACLE_SPACING = 700.0     # min arc length between obstacles
START_CLEAR = 450.0          # no obstacles this close (arc length) after/before the spawn
SWERVE_LENGTH = 320.0        # px of road used to swerve into / out of an obstacle's gap

# half_width: road half width range (px; constant if equal). kmax / amp: highest
# harmonic and amplitude of the shape perturbation (more, sharper bends). min_radius:
# tightest centreline bend (px). obstacles / obstacle_r: count and radius ranges.
PRESETS = {
    "easy":   dict(half_width=(110, 110), kmax=4, amp=0.35, min_radius=320,
                   obstacles=(0, 0), obstacle_r=(0, 0)),
    "medium": dict(half_width=(75, 105),  kmax=6, amp=0.35, min_radius=200,
                   obstacles=(2, 4), obstacle_r=(18, 28)),
    "hard":   dict(half_width=(55, 90),   kmax=8, amp=0.35, min_radius=120,
                   obstacles=(5, 8), obstacle_r=(20, 32)),
}


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _resample(points, step):
    """Closed polyline -> points every ``step`` px of arc length (first point kept)."""
    pts = np.asarray(points, dtype=np.float64)
    pts = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    targets = np.arange(0.0, total, step)
    x = np.interp(targets, s, pts[:, 0])
    y = np.interp(targets, s, pts[:, 1])
    return np.stack([x, y], axis=1), total


def _curvature_radius(c, stencil=6):
    """Radius of curvature at each point of a closed, evenly spaced polyline.

    Uses the circle through the points ``stencil`` samples before and after (30 px for
    5 px spacing): wide enough to ignore sub-pixel kinks, well below the ~57 px turning
    radius of a car at minimum speed.
    """
    prev, nxt = np.roll(c, stencil, axis=0), np.roll(c, -stencil, axis=0)
    a = np.hypot(*(c - prev).T)
    b = np.hypot(*(nxt - c).T)
    d = np.hypot(*(nxt - prev).T)
    cross = np.abs((c - prev)[:, 0] * (nxt - c)[:, 1] - (c - prev)[:, 1] * (nxt - c)[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a * b * d / (2.0 * cross)
    return np.where(cross < 1e-9, np.inf, r)


def _normals(c):
    """Unit left-hand normals of a closed polyline (perpendicular to the direction of travel)."""
    t = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    t /= np.hypot(*t.T)[:, None]
    return np.stack([-t[:, 1], t[:, 0]], axis=1)


def _min_clearance(c, half_width_max):
    """Smallest distance between centreline points that are far apart along the loop."""
    n = len(c)
    skip = int(math.ceil((4 * half_width_max + MIN_WALL_PX) / STEP))   # ignore nearby arc
    best = np.inf
    idx = np.arange(n)
    for i in range(0, n, 2):
        arc = np.abs(idx - i)
        arc = np.minimum(arc, n - arc)
        far = arc > skip
        if far.any():
            best = min(best, float(np.hypot(*(c[far] - c[i]).T).min()))
    return best


def random_centreline(rng, preset, size):
    """A random closed centreline (evenly spaced, STEP px apart), or None if rejected."""
    theta = np.linspace(0, 2 * math.pi, 4000, endpoint=False)
    r = np.ones_like(theta)
    for k in range(2, preset["kmax"] + 1):
        r += rng.normal(0, preset["amp"] / k) * np.cos(k * theta + rng.uniform(0, 2 * math.pi))
    sx, sy = rng.uniform(0.7, 1.0, 2)                   # stretch: longer straights
    rot = rng.uniform(0, 2 * math.pi)
    xs = size * 0.32 * r * np.cos(theta) * sx
    ys = size * 0.32 * r * np.sin(theta) * sy
    pts = np.stack([xs * math.cos(rot) - ys * math.sin(rot) + size / 2,
                    xs * math.sin(rot) + ys * math.cos(rot) + size / 2], axis=1)
    if rng.random() < 0.5:
        pts = pts[::-1]                                 # clockwise or counter-clockwise

    c, length = _resample(pts, STEP)
    hw_max = preset["half_width"][1]
    if c.min() < hw_max + MARGIN_PX or c.max() > size - hw_max - MARGIN_PX:
        return None
    if _curvature_radius(c).min() < preset["min_radius"]:
        return None
    if _min_clearance(c, hw_max) < 2 * hw_max + MIN_WALL_PX:
        return None
    return c, length


def random_widths(rng, preset, n):
    """Road half width at each of the ``n`` centreline points (smooth, 1-3 cycles per lap)."""
    lo, hi = preset["half_width"]
    if lo == hi:
        return np.full(n, float(lo))
    s = np.linspace(0, 2 * math.pi, n, endpoint=False)
    w = sum(rng.normal() * np.cos(k * s + rng.uniform(0, 2 * math.pi)) for k in (1, 2, 3))
    w = (w - w.min()) / max(1e-9, w.max() - w.min())
    return lo + (hi - lo) * w


def _stamp_discs(grid, points, radii, value):
    """Set every pixel within ``radii[i]`` of ``points[i]`` to ``value``."""
    cache = {}
    for (x, y), rad in zip(points, radii):
        r = int(math.ceil(rad))
        if r not in cache:
            yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
            cache[r] = (yy, xx)
        yy, xx = cache[r]
        disc = xx * xx + yy * yy <= rad * rad
        ix, iy = int(round(x)), int(round(y))
        grid[iy - r:iy + r + 1, ix - r:ix + r + 1][disc] = value


def rasterize_road(c, half_widths, size):
    """(H, W) bool array: True = road, i.e. within the local half width of the centreline."""
    road = np.zeros((size, size), dtype=bool)
    every = max(1, int(half_widths.min() / 4 / STEP))
    _stamp_discs(road, c[::every], half_widths[::every], True)
    return road


def _ray_to_wall(road, x, y, dx, dy, limit=1000):
    """Distance from (x, y) along (dx, dy) to the first wall pixel (or the border)."""
    h, w = road.shape
    for d in range(limit):
        ix, iy = int(x + dx * d), int(y + dy * d)
        if not (0 <= ix < w and 0 <= iy < h) or not road[iy, ix]:
            return d
    return limit


def place_checkpoints(c, road):
    """Wall-to-wall checkpoint segments every CHECKPOINT_SPACING px, in driving order."""
    n = len(c)
    normals = _normals(c)
    first = int(round(FIRST_CHECKPOINT_AT / STEP))
    every = int(round(CHECKPOINT_SPACING / STEP))
    last = n - int(round(CHECKPOINT_SPACING / 2 / STEP))  # leave the start area clear
    cps = []
    for i in range(first, last, every):
        (x, y), (nx, ny) = c[i], normals[i]
        a = _ray_to_wall(road, x, y, nx, ny)
        b = _ray_to_wall(road, x, y, -nx, -ny)
        cps.append([int(round(x + nx * a)), int(round(y + ny * a)),
                    int(round(x - nx * b)), int(round(y - ny * b))])
    return cps


def _swerve_window(n, centre, half_flat):
    """Weights (0..1) along the loop: 1 within ``half_flat`` samples of ``centre``, then a
    cosine ramp down over SWERVE_LENGTH."""
    idx = np.arange(n)
    d = np.abs(idx - centre)
    d = np.minimum(d, n - d) * STEP
    ramp = SWERVE_LENGTH
    w = np.where(d <= half_flat, 1.0, 0.5 * (1 + np.cos(np.pi * np.clip((d - half_flat) / ramp, 0, 1))))
    return w


def _guide_clear(wall, guide, idx):
    """Whether a disc of CAR_CLEARANCE_PX around each ``guide[idx]`` point is free of walls."""
    h, w = wall.shape
    angles = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    for radius in (CAR_CLEARANCE_PX * 0.5, CAR_CLEARANCE_PX):
        pts = guide[idx][:, None, :] + radius * ring[None]
        xs = np.clip(pts[..., 0].astype(int), 0, w - 1)
        ys = np.clip(pts[..., 1].astype(int), 0, h - 1)
        if wall[ys, xs].any():
            return False
    return not wall[np.clip(guide[idx][:, 1].astype(int), 0, h - 1),
                    np.clip(guide[idx][:, 0].astype(int), 0, w - 1)].any()


def place_obstacles(rng, preset, c, half_widths, road):
    """Add round obstacles (as wall) to ``road`` in place.

    Returns ``(obstacles, guide)``: a list of ``[x, y, r]`` and the guide line (the
    centreline swerving through each obstacle's gap). Obstacles that can't be placed
    with a clear, smooth guide are skipped.
    """
    n = len(c)
    normals = _normals(c)
    offset = np.zeros(n)                     # guide = c + normals * offset
    wall = ~road
    obstacles = []
    taken = []
    want = int(rng.integers(*preset["obstacles"], endpoint=True))
    lo = int(START_CLEAR / STEP)
    for _ in range(want * 30):
        if len(obstacles) >= want:
            break
        i = int(rng.integers(lo, n - lo))
        if any(min(abs(i - j), n - abs(i - j)) * STEP < OBSTACLE_SPACING for j in taken):
            continue
        hw = half_widths[i]
        r = float(rng.uniform(*preset["obstacle_r"]))
        if 2 * hw - 2 * r < MIN_GAP_PX:      # road too narrow here for this obstacle
            continue
        gap = float(rng.uniform(MIN_GAP_PX, min(2 * hw - 2 * r, MIN_GAP_PX + 40)))
        side = 1 if rng.random() < 0.5 else -1          # which side the obstacle sits on
        o = side * (gap - hw + r)                       # obstacle centre offset
        q = -side * (hw - gap / 2)                      # centre of the gap (guide offset)

        win = _swerve_window(n, i, r + CAR_CLEARANCE_PX + 20)
        new_offset = offset * (1 - win) + q * win
        guide = c + normals * new_offset[:, None]
        if _curvature_radius(guide).min() < MIN_GUIDE_RADIUS:
            continue
        ox, oy = c[i] + normals[i] * o
        trial = wall.copy()
        _stamp_discs(trial, [(ox, oy)], [r], True)
        near = np.flatnonzero(win > 0)
        if not _guide_clear(trial, guide, near):
            continue
        wall, offset = trial, new_offset
        obstacles.append([int(round(ox)), int(round(oy)), int(round(r))])
        taken.append(i)
    road[:] = ~wall
    return obstacles, c + normals * offset[:, None]


def start_pose(c):
    """Spawn on the centreline at arc 0, heading along the road (degrees, CCW, 0 = +x)."""
    (x0, y0), (x1, y1) = c[0], c[3]
    return [int(round(x0)), int(round(y0))], int(round(math.degrees(math.atan2(-(y1 - y0), x1 - x0)))) % 360


def generate_track(seed, difficulty, size=4000, max_tries=500):
    """Generate one track. Returns a dict with road (H, W bool), centreline, guide,
    obstacles, checkpoints, start_pos, start_angle and lap length. Raises RuntimeError
    if no candidate fits."""
    preset = PRESETS[difficulty]
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        got = random_centreline(rng, preset, size)
        if got is None:
            continue
        c, length = got
        widths = random_widths(rng, preset, len(c))
        road = rasterize_road(c, widths, size)
        if not _guide_clear(~road, c, np.arange(len(c))):
            continue
        checkpoints = place_checkpoints(c, road)       # before obstacles: wall to wall
        obstacles, guide = place_obstacles(rng, preset, c, widths, road)
        pos, angle = start_pose(c)
        return dict(road=road, centreline=c, guide=guide, half_widths=widths, obstacles=obstacles,
                    checkpoints=checkpoints, start_pos=pos, start_angle=angle, length=length)
    raise RuntimeError(f"no valid {difficulty} track found for seed {seed} in {max_tries} tries")


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_png(path, rgb):
    """Write an (H, W, 3) uint8 array as an 8-bit RGB PNG (no pygame/PIL needed)."""
    h, w, _ = rgb.shape
    raw = np.zeros((h, 1 + w * 3), dtype=np.uint8)       # filter byte 0 per row
    raw[:, 1:] = rgb.reshape(h, w * 3)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw.tobytes(), 6)))
        f.write(chunk(b"IEND", b""))


def save_track(key, name, track, register=True):
    image_path = f"assets/tracks/{key}.png"
    cp_path = f"data/tracks/{key}.json"
    os.makedirs(os.path.dirname(image_path), exist_ok=True)
    os.makedirs(os.path.dirname(cp_path), exist_ok=True)
    rgb = np.full(track["road"].shape + (3,), 255, dtype=np.uint8)
    rgb[track["road"]] = 0
    write_png(image_path, rgb)
    with open(cp_path, "w") as f:
        json.dump(track["checkpoints"], f, indent=4)
    if not register:
        return None
    # ~2 laps at a modest 12 px/frame, in whole minutes of simulated time.
    max_frames = int(min(10800, max(3600, math.ceil(2 * track["length"] / 12 / 3600) * 3600)))
    return register_track(key, {
        "image": image_path,
        "checkpoints": cp_path,
        "start_pos": track["start_pos"],
        "start_angle": track["start_angle"],
    }, defaults={"name": name, "max_frames": max_frames})


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate random closed-loop training tracks.")
    parser.add_argument("--count", type=int, default=6, help="number of tracks (default 6)")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard", "mixed"], default="mixed",
                        help="'mixed' splits the count evenly over easy, medium, hard (default)")
    parser.add_argument("--seed", type=int, default=1, help="seed of the first track (default 1)")
    parser.add_argument("--size", type=int, default=4000, help="image size in px (default 4000)")
    parser.add_argument("--no-register", action="store_true", help="don't add them to track_config.json")
    args = parser.parse_args(argv)

    levels = ["easy", "medium", "hard"]
    for i in range(args.count):
        difficulty = levels[i * len(levels) // args.count] if args.difficulty == "mixed" else args.difficulty
        seed = args.seed + i
        key = f"gen_{difficulty}_{seed}"
        track = generate_track(seed, difficulty, args.size)
        idx = save_track(key, f"Generated {difficulty.title()} {seed}", track, register=not args.no_register)
        where = f"track id {idx}" if idx is not None else "not registered"
        print(f"{key}: {len(track['checkpoints'])} checkpoints, {len(track['obstacles'])} obstacles, "
              f"road {2 * track['half_widths'].min():.0f}-{2 * track['half_widths'].max():.0f}px wide, "
              f"lap {track['length']:.0f}px ({where})")
    print("Now run: python tools/validate_track.py")


if __name__ == "__main__":
    main()
