"""Car (render state) and manual mode (play.HumanDriver) on the shared world rules."""

import importlib.util
import math

import numpy as np
import pygame
import pytest

from src.ai.vector_physics import CAR_SIZE_X, CAR_SIZE_Y, box_corners
from src.render.car import Car
from src.render.track import Track
from src.tracks import LoadedTrack


def _play():
    spec = importlib.util.spec_from_file_location("play", "play.py")
    play = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(play)
    return play


def _track(w, h, fill=(0, 0, 0), checkpoints=(), start=(100, 100), angle=0, paint=None):
    """A LoadedTrack built in memory: ``fill`` everywhere, then ``paint(mask_surface)``."""
    pygame.init()
    t = Track(w, h)
    t.mask_surface.fill(fill)
    if paint:
        paint(t.mask_surface)
    return LoadedTrack("t", "T", "", "", None, list(checkpoints), start, angle, 7200, t)


class _Keys(dict):
    def __getitem__(self, k):
        return self.get(k, False)


def test_car_defaults_and_drawn_corners_are_the_hitbox():
    car = Car([100, 100], angle=30)
    assert car.speed == Car.DEFAULT_SPEED and car.alive and car.angle == 30
    assert car.center == [100 + CAR_SIZE_X / 2, 100 + CAR_SIZE_Y / 2]
    car.refresh_corners_positions()
    assert car.corners == [list(c) for c in box_corners(*car.center, 30)]
    (x0, y0), (x1, y1), (x2, y2) = car.corners[:3]
    assert math.hypot(x1 - x0, y1 - y0) == pytest.approx(CAR_SIZE_X)      # front to rear
    assert math.hypot(x2 - x1, y2 - y1) == pytest.approx(CAR_SIZE_Y)      # side to side


# ---------------------------------------------------------------------------
# Regression: manual mode only treated exact white as wall, while training uses
# "red channel > 200". On track 3, 86% of the wall pixels are not pure white, so
# `play.py --crash` could drive straight through them.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("color, is_wall", [
    ((255, 255, 255), True),
    ((255, 0, 0), True),        # red obstacles
    ((230, 230, 230), True),    # off-white (anti-aliased / imported tracks)
    ((201, 0, 0), True),
    ((200, 200, 200), False),   # grey road
    ((0, 0, 255), False),       # blue road
    ((0, 0, 0), False),
])
def test_manual_crash_uses_training_wall_rule(color, is_wall):
    play = _play()
    driver = play.HumanDriver(_track(400, 200, fill=color), collisions=True)
    driver.update()
    assert driver.alive is (not is_wall)


def test_manual_god_mode_never_crashes():
    play = _play()
    driver = play.HumanDriver(_track(400, 200, fill=(255, 255, 255)), collisions=False)
    for _ in range(5):
        driver.update()
    assert driver.alive


def test_manual_uses_the_training_hitbox():
    """The 30x30 box (not the old ~26x15 drawn shape) decides crashes in manual mode too."""
    play = _play()
    # Wall starts 2px beyond the box's right side.
    track = _track(400, 200, paint=lambda s: pygame.draw.rect(s, (255, 255, 255), (115 + 15 + 2, 0, 50, 200)),
                   start=(115, 100))
    driver = play.HumanDriver(track, collisions=True)
    driver.vp.speed[0] = 3.0                       # front edge moves 3px: into the wall
    driver.update()
    assert not driver.alive


def test_manual_sensor_stops_at_non_white_wall():
    play = _play()
    track = _track(1000, 200, paint=lambda s: pygame.draw.rect(s, (230, 30, 30), (300, 0, 20, 200)),
                   start=(100, 100))
    driver = play.HumanDriver(track)
    straight = driver.car.sensors[Car.SENSOR_ANGLES.index(0)]
    assert straight == [(300, 100), 200]
    assert len(driver.car.sensors) == len(Car.SENSOR_ANGLES)


def test_manual_scores_checkpoints_like_training():
    """Regression: manual mode never advanced checkpoints, so its fitness never grew."""
    play = _play()
    driver = play.HumanDriver(_track(1000, 1000, checkpoints=[[200, 0, 200, 300]], start=(115, 115)))
    keys = _Keys({pygame.K_w: True})
    for _ in range(40):
        driver.handle_input(keys)
        driver.update()
    assert driver.checkpoints_crossed == 1
    assert driver.fitness > 0
    assert driver.car.position[0] > 100


def test_manual_coasts_to_a_stop_and_steers_in_reverse():
    play = _play()
    driver = play.HumanDriver(_track(1000, 1000, start=(500, 500)))
    driver.vp.speed[0] = 1.0
    for _ in range(10):
        driver.handle_input(_Keys())
    assert driver.speed == 0
    driver.vp.speed[0] = -5.0
    driver.handle_input(_Keys({pygame.K_a: True}))
    assert float(driver.vp.angle[0]) == pytest.approx(-play.HumanDriver.TURN_SPEED)
    assert np.isclose(driver.speed, -5.0 + play.HumanDriver.FRICTION)
