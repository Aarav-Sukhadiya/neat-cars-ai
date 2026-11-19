"""
World rules: how every car moves, collides, crosses checkpoints, starves and scores.

One implementation for every car, AI or human. Per-car state (position, heading, speed,
checkpoint progress, ...) lives in flat arrays indexed by car, and one
:meth:`VectorizedPhysics.advance` moves *all* cars by one frame.

How the controls change a car's speed and heading is the control seam:

* AI cars (training): :meth:`VectorizedPhysics.apply_actions` with one discrete action per
  car (turn left / right, accelerate, brake); :meth:`step` = actions + advance.
* A human driver (``play.py``): analog handling writes ``speed`` / ``angle`` directly,
  then calls :meth:`advance` (optionally without collisions or starvation).

Coordinate conventions:

* ``x, y``   – top-left corner of the car's ``CAR_SIZE_X`` x ``CAR_SIZE_Y`` box, in track pixels.
* ``cx, cy`` – centre of the car (``x + CAR_SIZE_X / 2`` ...).
* ``angle``  – heading in degrees, counter-clockwise, 0 = facing +x (right).
  Screen y grows downward, so motion uses ``radians(360 - angle)``.
* ``track_pixels`` – ``(H, W)`` uint8 wall map, ``255`` = wall (:func:`src.tracks.wall_map`).
"""

import math

import numpy as np

# The car: a CAR_SIZE_X x CAR_SIZE_Y box (the hitbox, also what is drawn).
CAR_SIZE_X = 30
CAR_SIZE_Y = 30

# AI control model.
START_SPEED = 10                 # px/frame at the start of an episode
MINIMUM_SPEED = 10               # braking never goes below this
ANGLE_INCREMENT = 10             # degrees per turn action
SPEED_INCREMENT = 1              # px/frame per accelerate / brake action

# Fitness.
CHECKPOINT_REWARD = 1000.0       # base reward for crossing a checkpoint
CHECKPOINT_TIME_BONUS = 500.0    # bonus, minus frames taken since the previous checkpoint
STARVATION_FRAMES = 300          # die if no checkpoint is crossed for this many frames

# Swept collision: a car moving more than this per frame also has its corners tested at
# evenly spaced points along the frame's path (at most this far apart), so fast cars
# can't jump over walls. Equal to MINIMUM_SPEED, so cars at minimum speed are tested at
# their end position only. Walls must be at least this thick.
COLLISION_SUBSTEP_PX = 10.0

# Box corners relative to the centre, un-rotated: (along the heading, across it).
# Order: front-left, rear-left, rear-right, front-right.
_CORNER_DX = (CAR_SIZE_X / 2, -CAR_SIZE_X / 2, -CAR_SIZE_X / 2, CAR_SIZE_X / 2)
_CORNER_DY = (-CAR_SIZE_Y / 2, -CAR_SIZE_Y / 2, CAR_SIZE_Y / 2, CAR_SIZE_Y / 2)


def box_corners(cx: float, cy: float, angle: float) -> list:
    """The 4 corners ``[(x, y), ...]`` of a car box centred on (cx, cy), heading ``angle``
    (front-left, rear-left, rear-right, front-right)."""
    r = math.radians(360 - angle)
    c, s = math.cos(r), math.sin(r)
    return [(cx + dx * c - dy * s, cy + dx * s + dy * c) for dx, dy in zip(_CORNER_DX, _CORNER_DY)]


def pose_is_clear(wall: np.ndarray, cx: float, cy: float, angle: float, ahead: float = 0.0) -> bool:
    """The car box at (cx, cy) heading ``angle``, and ``ahead`` px of road in front of its
    centre, are on the map and free of walls. ``wall``: (H, W) bool or wall map."""
    h, w = wall.shape
    r = math.radians(360 - angle)
    c, s = math.cos(r), math.sin(r)
    pts = box_corners(cx, cy, angle) + [(cx + c * d, cy + s * d) for d in np.arange(0, ahead, 5.0)]
    return all(0 <= x < w and 0 <= y < h and not wall[int(y), int(x)] for x, y in pts)


def distance_to_segment(p, a, b) -> float:
    """Shortest distance from point ``p`` to the segment ``a``-``b`` (how far a car is
    from a checkpoint line)."""
    (px, py), (sx, sy), (ex, ey) = p, a, b
    mag_sq = (ex - sx) ** 2 + (ey - sy) ** 2
    if mag_sq == 0:
        return math.hypot(px - sx, py - sy)
    u = max(0.0, min(1.0, ((px - sx) * (ex - sx) + (py - sy) * (ey - sy)) / mag_sq))
    return math.hypot(px - (sx + u * (ex - sx)), py - (sy + u * (ey - sy)))


class VectorizedPhysics:
    def __init__(self, positions, angles, track_width: int, track_height: int, checkpoints,
                 speeds=None):
        """
        Args:
            positions: top-left corner of each car's box, ``(N, 2)`` (or one ``[x, y]`` for N=1).
            angles: starting heading, one per car or one for all.
            checkpoints: segments ``[x1, y1, x2, y2]`` in the order they must be crossed.
            speeds: starting speed, one per car or one for all (default :data:`START_SPEED`).
        """
        positions = np.asarray(positions, dtype=np.float32).reshape(-1, 2)
        n = self.num_cars = len(positions)
        self.track_width = track_width
        self.track_height = track_height

        self.alive = np.ones(n, dtype=bool)
        self.x = positions[:, 0].copy()
        self.y = positions[:, 1].copy()
        self.angle = np.broadcast_to(np.asarray(angles, dtype=np.float32), (n,)).copy()
        self.speed = np.broadcast_to(np.asarray(START_SPEED if speeds is None else speeds,
                                                dtype=np.float32), (n,)).copy()

        self.cx = self.x + CAR_SIZE_X / 2
        self.cy = self.y + CAR_SIZE_Y / 2

        self.driven_distance = np.zeros(n, dtype=np.float32)
        self.speed_penalty = np.zeros(n, dtype=np.float32)
        self.frames_alive = np.zeros(n, dtype=np.int32)
        self.max_fitness = np.zeros(n, dtype=np.float32)

        self._corners_dx = np.array(_CORNER_DX, dtype=np.float32)
        self._corners_dy = np.array(_CORNER_DY, dtype=np.float32)

        # Checkpoint tracking
        self.has_checkpoints = len(checkpoints) > 0
        if self.has_checkpoints:
            self.checkpoints = np.array(checkpoints, dtype=np.float32)  # (N_cp, 4): x1, y1, x2, y2
            self.cp_index = np.zeros(n, dtype=np.int32)
            self.cp_fitness = np.zeros(n, dtype=np.float32)
            self.frames_since_cp = np.zeros(n, dtype=np.int32)
        else:
            # Constants for the no-checkpoint fallback reward.
            diagonal = float(np.hypot(track_width, track_height))
            self._distance_normalizer = diagonal / 2
            self._max_expected_speed = diagonal / 100
            self._penalty_factor = diagonal / 1000
            self._progress_distance = diagonal * 0.75

    @staticmethod
    def ccw(A_x, A_y, B_x, B_y, C_x, C_y):
        """Vectorised counter-clockwise orientation test for points A, B, C."""
        return (C_y - A_y) * (B_x - A_x) > (B_y - A_y) * (C_x - A_x)

    def _active_checkpoints(self):
        return self.checkpoints[self.cp_index % len(self.checkpoints)]  # (N, 4)

    # ------------------------------------------------------------------
    # Control models
    # ------------------------------------------------------------------

    def apply_actions(self, choices) -> None:
        """AI control: one discrete action per car (0=Left, 1=Right, 2=Accelerate, 3=Brake).
        Entries for dead cars are ignored."""
        alive_mask = self.alive
        left = (choices == 0) & alive_mask
        right = (choices == 1) & alive_mask
        accel = (choices == 2) & alive_mask
        brake = (choices == 3) & alive_mask

        self.angle[left] += ANGLE_INCREMENT
        self.angle[right] -= ANGLE_INCREMENT

        self.speed[accel] += SPEED_INCREMENT
        self.speed[brake] = np.maximum(MINIMUM_SPEED, self.speed[brake] - SPEED_INCREMENT)

        # Brake penalty (only used by the no-checkpoint fallback reward)
        self.speed_penalty[brake & (self.speed <= MINIMUM_SPEED)] += 1

    def step(self, choices, track_pixels) -> None:
        """Advance every alive AI car by one frame: :meth:`apply_actions`, then :meth:`advance`."""
        if not np.any(self.alive):
            return
        self.apply_actions(choices)
        self.advance(track_pixels)

    # ------------------------------------------------------------------
    # World rules
    # ------------------------------------------------------------------

    def advance(self, track_pixels, collisions: bool = True, starvation: bool = True) -> None:
        """Move every alive car one frame at its current speed and heading, then apply the
        rules: wall / off-map crashes (``collisions``), checkpoint crossings, and death
        after STARVATION_FRAMES without a checkpoint (``starvation``)."""
        alive_mask = self.alive
        if not np.any(alive_mask):
            return

        self.frames_alive[alive_mask] += 1

        # Kinematics
        radians = np.radians(360 - self.angle)
        cos_a = np.cos(radians)
        sin_a = np.sin(radians)

        old_cx = self.cx
        old_cy = self.cy

        self.x[alive_mask] += cos_a[alive_mask] * self.speed[alive_mask]
        self.y[alive_mask] += sin_a[alive_mask] * self.speed[alive_mask]
        self.driven_distance[alive_mask] += np.abs(self.speed[alive_mask])   # reversing (human) counts too

        self.cx = self.x + CAR_SIZE_X / 2
        self.cy = self.y + CAR_SIZE_Y / 2

        if collisions:
            # Test the 4 rotated corners of the car's box against the wall map; leaving
            # the track image counts as a crash.
            hit_wall = self._corners_hit(self.cx, self.cy, cos_a, sin_a, track_pixels)

            # Swept test for fast cars: also check intermediate positions along this frame's
            # path, so a car can't skip over (or end up straddling) a wall.
            n_sub = np.ceil(np.abs(self.speed) / COLLISION_SUBSTEP_PX).astype(np.int32)
            n_max = int(n_sub[alive_mask].max()) if np.any(alive_mask) else 1
            for k in range(1, n_max):
                idx = np.flatnonzero(alive_mask & ~hit_wall & (n_sub > k))
                if len(idx) == 0:
                    break
                frac = (k / n_sub[idx]).astype(np.float32)
                mid_cx = old_cx[idx] + (self.cx[idx] - old_cx[idx]) * frac
                mid_cy = old_cy[idx] + (self.cy[idx] - old_cy[idx]) * frac
                hit_wall[idx] |= self._corners_hit(mid_cx, mid_cy, cos_a[idx], sin_a[idx], track_pixels)

            # A car that crashes this frame does not also score a checkpoint crossed this frame
            # (alive_mask is the same array as self.alive).
            self.alive[alive_mask & hit_wall] = False

        # Checkpoints: did the centre's path this frame cross the car's next checkpoint line?
        if self.has_checkpoints:
            active_cps = self._active_checkpoints()
            p3_x, p3_y = active_cps[:, 0], active_cps[:, 1]
            p4_x, p4_y = active_cps[:, 2], active_cps[:, 3]

            ccw1 = self.ccw(old_cx, old_cy, self.cx, self.cy, p3_x, p3_y)
            ccw2 = self.ccw(old_cx, old_cy, self.cx, self.cy, p4_x, p4_y)
            ccw3 = self.ccw(old_cx, old_cy, p3_x, p3_y, p4_x, p4_y)
            ccw4 = self.ccw(self.cx, self.cy, p3_x, p3_y, p4_x, p4_y)

            intersect = (ccw1 != ccw2) & (ccw3 != ccw4) & alive_mask

            self.cp_index[intersect] += 1
            self.cp_fitness[intersect] += CHECKPOINT_REWARD + np.maximum(
                0.0, CHECKPOINT_TIME_BONUS - self.frames_since_cp[intersect])
            self.frames_since_cp[intersect] = 0

            self.frames_since_cp[alive_mask] += 1
            if starvation:
                starved = self.frames_since_cp > STARVATION_FRAMES
                self.alive[alive_mask & starved] = False

    def _corners_hit(self, cx, cy, cos_a, sin_a, track_pixels):
        """Whether any of the 4 rotated box corners around (cx, cy) is a wall or off the map."""
        hit = np.zeros(len(cx), dtype=bool)
        for dx, dy in zip(self._corners_dx, self._corners_dy):
            corner_x = cx + dx * cos_a - dy * sin_a
            corner_y = cy + dx * sin_a + dy * cos_a

            off_map = ((corner_x < 0) | (corner_x >= self.track_width) |
                       (corner_y < 0) | (corner_y >= self.track_height))
            cx_int = np.clip(corner_x.astype(np.int32), 0, self.track_width - 1)
            cy_int = np.clip(corner_y.astype(np.int32), 0, self.track_height - 1)

            hit |= off_map | (track_pixels[cy_int, cx_int] == 255)
        return hit

    # ------------------------------------------------------------------
    # Fitness
    # ------------------------------------------------------------------

    def update_fitness(self):
        """Update ``max_fitness`` (the NEAT fitness) for every car still alive.

        With checkpoints: ``checkpoint score - distance to the next checkpoint line``,
        keeping the best value ever reached (so fitness never decreases).
        Without checkpoints: a distance / speed based fallback (:meth:`_fallback_reward`).
        """
        alive_mask = self.alive
        if not np.any(alive_mask):
            return

        if not self.has_checkpoints:
            current_fit = self._fallback_reward()
        else:
            active_cps = self._active_checkpoints()

            px, py = self.cx, self.cy
            sx, sy = active_cps[:, 0], active_cps[:, 1]
            ex, ey = active_cps[:, 2], active_cps[:, 3]

            # Distance from the car centre to the checkpoint segment.
            line_mag_sq = (ex - sx) ** 2 + (ey - sy) ** 2
            u = ((px - sx) * (ex - sx) + (py - sy) * (ey - sy)) / np.maximum(1e-5, line_mag_sq)
            u = np.clip(u, 0, 1)
            ix = sx + u * (ex - sx)
            iy = sy + u * (ey - sy)

            dist_to_next = np.hypot(px - ix, py - iy)
            current_fit = self.cp_fitness - dist_to_next

        improved = (current_fit > self.max_fitness) & alive_mask
        self.max_fitness[improved] = current_fit[improved]

    def _fallback_reward(self):
        """Distance/speed based reward used when a track has no checkpoints."""
        distance_reward = self.driven_distance / self._distance_normalizer
        speed_reward = np.sqrt(np.maximum(self.speed, 0) / self._max_expected_speed)
        malus = self.speed_penalty / self._penalty_factor
        progress_factor = np.minimum(1.0, self.driven_distance / self._progress_distance)
        return ((distance_reward + speed_reward - malus) * (1 + progress_factor)).astype(np.float32)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def sync_to_cars(self, cars, indices):
        """Copy array state onto the ``Car`` render objects ``cars[i]`` for i in ``indices``."""
        for i in indices:
            car = cars[i]
            car.position[0] = float(self.x[i])
            car.position[1] = float(self.y[i])
            car.angle = float(self.angle[i])
            car.speed = float(self.speed[i])
            car.alive = bool(self.alive[i])
            car.center = [float(self.cx[i]), float(self.cy[i])]
            car.max_fitness_achieved = float(self.max_fitness[i])
            car.driven_distance = float(self.driven_distance[i])
            car.frames_alive = int(self.frames_alive[i])
            car.refresh_corners_positions()
