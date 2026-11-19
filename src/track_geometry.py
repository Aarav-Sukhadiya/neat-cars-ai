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
