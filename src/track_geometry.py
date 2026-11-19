"""Track-authoring geometry shared by the track tools and random starts.

Pure functions (no pygame). Road maps are ``(H, W)`` bool arrays, ``True`` = road.
Angles are in degrees, counter-clockwise, 0 = +x (the physics convention); screen y
grows downward.

* :func:`heading_deg`: the start angle that points from one point towards another.
* :func:`checkpoint_across`: a checkpoint laid across the road at a point, wall to wall
  (or a fixed half width when there is no road map yet).
* :func:`checkpoints_along`: walk a polyline and drop one every ``spacing`` px.
* :func:`spawn_behind`: where to start a car so it crosses a given checkpoint first
  (a car whose centre starts exactly on a checkpoint line never registers it).
"""

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

SPAWN_BEHIND_PX = 40        # default distance between the spawn point and checkpoint 0


def heading_deg(p0, p1) -> float:
    """Angle (degrees, CCW, 0 = +x) of the direction from ``p0`` to ``p1``."""
    return math.degrees(math.atan2(-(p1[1] - p0[1]), p1[0] - p0[0]))


def checkpoint_midpoint(cp) -> Tuple[float, float]:
    return (cp[0] + cp[2]) / 2, (cp[1] + cp[3]) / 2


def spawn_behind(cp, angle: float, distance: float = SPAWN_BEHIND_PX) -> Tuple[float, float]:
    """Car centre ``distance`` px before the midpoint of checkpoint ``cp``, for a car
    heading ``angle`` (so it drives across ``cp`` first)."""
    mx, my = checkpoint_midpoint(cp)
    r = math.radians(360 - angle)
    return mx - math.cos(r) * distance, my - math.sin(r) * distance


def ray_to_road_edge(road: np.ndarray, x: float, y: float, dx: float, dy: float, limit: int = 1000) -> int:
    """Steps (1 px each) from (x, y) along (dx, dy) to the first non-road pixel or the
    image border, at most ``limit``."""
    h, w = road.shape
    for d in range(limit):
        ix, iy = int(x + dx * d), int(y + dy * d)
        if not (0 <= ix < w and 0 <= iy < h) or not road[iy, ix]:
            return d
    return limit


def normal_at(prev, nxt) -> Optional[Tuple[float, float]]:
    """Unit left-hand normal of the direction ``prev`` -> ``nxt`` (None if they coincide)."""
    dx, dy = nxt[0] - prev[0], nxt[1] - prev[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return None
    return -dy / length, dx / length


def checkpoint_across(point, normal, road: Optional[np.ndarray] = None, half_width: Optional[float] = None,
                      limit: int = 1000) -> List[int]:
    """Segment ``[x1, y1, x2, y2]`` through ``point`` along ``normal``: from road edge to
    road edge when ``road`` is given, else ``half_width`` px each side."""
    (x, y), (nx, ny) = point, normal
    if road is not None:
        a = ray_to_road_edge(road, x, y, nx, ny, limit)
        b = ray_to_road_edge(road, x, y, -nx, -ny, limit)
    else:
        a = b = half_width
    return [int(round(x + nx * a)), int(round(y + ny * a)), int(round(x - nx * b)), int(round(y - ny * b))]


def checkpoints_along(points: Sequence, spacing: float, road: Optional[np.ndarray] = None,
                      half_width: Optional[float] = None, limit: int = 1000) -> List[List[int]]:
    """Checkpoints across the road every ``spacing`` px of the polyline ``points``, in order.

    The first one is ``spacing`` px from the start (so a car spawned at ``points[0]``
    crosses it). Each is perpendicular to the local direction ``points[i-1] -> points[i+1]``.
    """
    cps = []
    acc = 0.0
    for i in range(1, len(points) - 1):
        p0, p1, p2 = points[i - 1], points[i], points[i + 1]
        acc += math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if acc < spacing:
            continue
        acc = 0.0
        normal = normal_at(p0, p2)
        if normal is not None:
            cps.append(checkpoint_across(p1, normal, road, half_width, limit))
    return cps


# ---------------------------------------------------------------------------
# Closed loops (evenly spaced centreline samples)
# ---------------------------------------------------------------------------

def resample_loop(points, step: float):
    """Closed polyline -> ``(points every step px of arc length, loop length)``, first point kept."""
    pts = np.asarray(points, dtype=np.float64)
    pts = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    targets = np.arange(0.0, total, step)
    x = np.interp(targets, s, pts[:, 0])
    y = np.interp(targets, s, pts[:, 1])
    return np.stack([x, y], axis=1), total


def loop_normals(c: np.ndarray) -> np.ndarray:
    """Unit left-hand normals of a closed polyline (perpendicular to the direction of travel)."""
    t = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    t /= np.hypot(*t.T)[:, None]
    return np.stack([-t[:, 1], t[:, 0]], axis=1)


def checkpoints_around_loop(c: np.ndarray, road: np.ndarray, step: float, spacing: float,
                            first_at: float) -> List[List[int]]:
    """Wall-to-wall checkpoints around a closed centreline ``c`` (samples ``step`` px apart,
    starting at the spawn point): the first ``first_at`` px ahead, then every ``spacing`` px,
    leaving the last ``spacing / 2`` px before the spawn point clear."""
    n = len(c)
    normals = loop_normals(c)
    first = int(round(first_at / step))
    every = int(round(spacing / step))
    last = n - int(round(spacing / 2 / step))
    return [checkpoint_across(c[i], normals[i], road) for i in range(first, last, every)]


def trace_loop(road: np.ndarray, start, heading: float, step: float = 5.0,
               max_length: float = 200_000.0) -> List[Tuple[float, float]]:
    """Follow a closed road from ``start`` (heading ``heading`` degrees) back to ``start``.

    Every ``step`` px: move forward, re-centre between the two road edges, and take the
    direction actually moved (over the last few points) as the new heading, so the path
    bends with the road. Returns the centreline points; raises ValueError if it leaves
    the road or doesn't come back to the start.
    """
    x, y = float(start[0]), float(start[1])
    h = math.radians(360 - float(heading))
    dx, dy = math.cos(h), math.sin(h)

    def recentre(px, py, ux, uy):
        nx, ny = -uy, ux
        left = ray_to_road_edge(road, px, py, nx, ny, 400)
        right = ray_to_road_edge(road, px, py, -nx, -ny, 400)
        shift = (left - right) / 2
        return px + nx * shift, py + ny * shift, (left + right) / 2

    x, y, half_width = recentre(x, y, dx, dy)
    pts = [(x, y)]
    close_px = max(2 * step, 0.75 * half_width)     # back across the start's cross-section
    travelled = 0.0
    while travelled < max_length:
        x, y, _ = recentre(x + dx * step, y + dy * step, dx, dy)
        inside = 0 <= int(x) < road.shape[1] and 0 <= int(y) < road.shape[0]
        if not inside or not road[int(y), int(x)]:
            raise ValueError(f"lost the road at ({x:.0f}, {y:.0f})")
        pts.append((x, y))
        travelled += step
        bx, by = pts[max(0, len(pts) - 4)]           # heading = direction over the last 3 steps
        length = math.hypot(x - bx, y - by)
        if length > 0:
            dx, dy = (x - bx) / length, (y - by) / length
        if travelled > 4 * close_px + 20 * step and math.hypot(x - pts[0][0], y - pts[0][1]) < close_px:
            return pts[:-1]
    raise ValueError("the road did not lead back to the start")
