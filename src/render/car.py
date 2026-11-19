"""
The ``Car`` object: what is drawn for one car (position, heading, sensors, colour).

The physics of every car, AI or human, lives in
:class:`src.ai.vector_physics.VectorizedPhysics`; ``Car`` objects are synced from it
(``sync_to_cars``) for rendering and stats. The size and speed constants here are the
world rules' own (``src/ai/vector_physics.py``), re-exported for the renderers.
"""

import pygame
from src.ai import vector_physics as world
from src.render import theme
from src.render.colors import Color


class Action:
    TURN_LEFT = 0
    TURN_RIGHT = 1
    ACCELERATE = 2
    BRAKE = 3


class Car:

    CAR_SIZE_X = world.CAR_SIZE_X
    CAR_SIZE_Y = world.CAR_SIZE_Y

    MINIMUM_SPEED = world.MINIMUM_SPEED
    ANGLE_INCREMENT = world.ANGLE_INCREMENT
    SPEED_INCREMENT = world.SPEED_INCREMENT

    DEFAULT_SPEED = world.START_SPEED
    DEFAULT_ANGLE = 0

    # Sensor ray directions relative to the car heading (degrees). These are the
    # network's 7 inputs, in order. Shared with the GPU raycaster.
    SENSOR_ANGLES = (-90, -45, -20, 0, 20, 45, 90)

    DRAW_SENSORS = False
    SENSORS_DRAW_DISTANCE = 1920   # max ray length in pixels

    def __init__(self, start_position: list, angle: float = None):
        """
        Args:
            start_position: top-left corner of the car's box.
            angle: heading in degrees (None = ``DEFAULT_ANGLE``).
        """
        self.position = list(start_position)
        self.angle = Car.DEFAULT_ANGLE if angle is None else angle
        self.speed = Car.DEFAULT_SPEED
        self.center = [
            self.position[0] + Car.CAR_SIZE_X / 2,
            self.position[1] + Car.CAR_SIZE_Y / 2
        ]
        self.corners = []
        self.sensors = []          # [[(hit_x, hit_y), distance], ...] from the raycaster
        self.alive = True

        self.max_fitness_achieved = 0.0
        self.driven_distance = 0
        self.frames_alive = 0

    # pragma: no cover
    def draw(self, screen: pygame.Surface, camera=None) -> None:
        """Draw the car polygon on the screen, applying camera offset if provided."""
        if not self.corners:
            return

        color = theme.CAR if self.alive else theme.BAD

        if camera:
            shifted_corners = [camera.apply(c) for c in self.corners]
        else:
            shifted_corners = self.corners

        pygame.draw.polygon(screen, color, shifted_corners)

        front_left = shifted_corners[3]
        front_right = shifted_corners[0]
        pygame.draw.line(screen, (200, 220, 255), front_left, front_right, 3)

        if Car.DRAW_SENSORS and self.alive and self.sensors:
            shifted_center = camera.apply(self.center) if camera else self.center
            for sensor in self.sensors:
                hit = camera.apply(sensor[0]) if camera else sensor[0]
                pygame.draw.line(screen, Color.GREEN, shifted_center, hit, 2)
                pygame.draw.circle(screen, Color.RED, hit, 4)

    def refresh_corners_positions(self) -> None:
        """Recompute ``corners`` from ``center`` and ``angle``: the collision box itself
        (front-left, rear-left, rear-right, front-right)."""
        self.corners = [list(c) for c in world.box_corners(self.center[0], self.center[1], self.angle)]
