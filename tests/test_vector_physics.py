import unittest
import numpy as np
from src.ai.vector_physics import VectorizedPhysics
from src.render.car import Car

class TestVectorPhysics(unittest.TestCase):
    def setUp(self):
        # Create dummy track and cars
        self.cars = [Car([500, 500]), Car([500, 500])]
        self.vp = VectorizedPhysics([[500, 500], [500, 500]], 0, 1000, 1000, [])
        
    def test_initialization(self):
        """Arrays start at the given pose, at START_SPEED"""
        self.assertEqual(len(self.vp.x), 2)
        self.assertEqual(self.vp.x[0], 500)
        self.assertEqual(self.vp.y[0], 500)
        self.assertTrue(self.vp.alive[0])
        self.assertEqual(self.vp.speed[0], 10.0)

    def test_kinematics(self):
        """Test if steering and accelerating update the tensors correctly"""
        # choices: 0=Left, 1=Right, 2=Accel, 3=Brake
        # Car 0: Accelerate, Car 1: Turn Left
        choices = np.array([2, 0], dtype=np.int32)
        
        # Track pixels dummy
        track_pixels = np.zeros((1000, 1000), dtype=np.uint8)
        
        initial_angle = self.vp.angle[1]
        
        self.vp.step(choices, track_pixels)
        
        # Car 0 should have increased speed
        self.assertAlmostEqual(self.vp.speed[0], 10.0 + Car.SPEED_INCREMENT)
        # Car 1 should have turned left (angle + increment)
        self.assertAlmostEqual(self.vp.angle[1], initial_angle + Car.ANGLE_INCREMENT)
        
    def test_sync_to_cars(self):
        """Test if the vector tensor state correctly pushes back to Python objects"""
        self.vp.x[0] = 777.0
        self.vp.speed[0] = 55.0
        self.vp.alive[0] = False
        
        self.vp.sync_to_cars(self.cars, np.array([0, 1]))
        
        self.assertEqual(self.cars[0].position[0], 777.0)
        self.assertEqual(self.cars[0].speed, 55.0)
        self.assertFalse(self.cars[0].alive)

    def test_sync_copies_distance_and_frames(self):
        """Regression: driven_distance/frames_alive were never synced (avg speed stat was always 0)."""
        track_pixels = np.zeros((1000, 1000), dtype=np.uint8)
        for _ in range(3):
            self.vp.step(np.array([2, 2], dtype=np.int32), track_pixels)
        self.vp.sync_to_cars(self.cars, np.array([0, 1]))
        self.assertEqual(self.cars[0].frames_alive, 3)
        self.assertAlmostEqual(self.cars[0].driven_distance, float(self.vp.driven_distance[0]))
        self.assertGreater(self.cars[0].driven_distance, 0)

    def test_leaving_the_map_is_a_crash(self):
        """Regression: off-map corners were clamped onto the edge pixel, so cars could escape."""
        vp = VectorizedPhysics([60, 35], 0, 100, 100, [])   # centre (75, 50), heading right, 10 px/frame
        open_track = np.zeros((100, 100), dtype=np.uint8)   # no walls at all
        for _ in range(3):
            vp.step(np.array([2], dtype=np.int32), open_track)
        self.assertFalse(vp.alive[0])

    def test_no_checkpoint_fallback_fitness(self):
        """Without checkpoints, fitness used to stay 0 forever; now it rewards distance."""
        track_pixels = np.zeros((1000, 1000), dtype=np.uint8)
        self.vp.step(np.array([2, 2], dtype=np.int32), track_pixels)
        self.vp.update_fitness()
        first = self.vp.max_fitness.copy()
        self.vp.step(np.array([2, 2], dtype=np.int32), track_pixels)
        self.vp.update_fitness()
        self.assertTrue(np.all(first > 0))
        self.assertTrue(np.all(self.vp.max_fitness > first))

    def test_fallback_penalises_braking_at_minimum_speed(self):
        track_pixels = np.zeros((1000, 1000), dtype=np.uint8)
        for _ in range(5):
            self.vp.step(np.array([2, 3], dtype=np.int32), track_pixels)   # car 1 brakes at the floor
        self.assertEqual(self.vp.speed_penalty[0], 0)
        self.assertEqual(self.vp.speed_penalty[1], 5)
        reward = self.vp._fallback_reward()
        self.assertGreater(reward[0], reward[1])

    def test_checkpoint_crossing_and_starvation(self):
        cps = [[520, 400, 520, 600], [900, 400, 900, 600]]
        vp = VectorizedPhysics([485, 485], 0, 1000, 1000, cps)   # centre (500, 500), heading right
        open_track = np.zeros((1000, 1000), dtype=np.uint8)
        vp.step(np.array([0], dtype=np.int32), open_track)   # turn left, still crosses x=520
        vp.step(np.array([2], dtype=np.int32), open_track)
        self.assertEqual(vp.cp_index[0], 1)
        self.assertGreaterEqual(vp.cp_fitness[0], 1000.0)
        # Spin in place long enough to starve.
        for _ in range(400):
            vp.step(np.array([0], dtype=np.int32), open_track)
        self.assertFalse(vp.alive[0])


if __name__ == '__main__':
    unittest.main()


# ---------------------------------------------------------------------------
# Regression: walls were only tested at each frame's end position and speed is
# uncapped, so a car moving faster than (wall thickness + car size) per frame
# jumped straight through thin walls.
# ---------------------------------------------------------------------------

import pytest  # noqa: E402


def _car_before_wall(speed, wall_x=500, wall_w=20):
    """One car heading +x whose front is 5px before a ``wall_w``-wide wall."""
    H, W = 200, 1000
    pixels = np.zeros((H, W), dtype=np.uint8)
    pixels[:, wall_x:wall_x + wall_w] = 255
    return VectorizedPhysics([wall_x - Car.CAR_SIZE_X - 5, 85], 0, W, H, [], speeds=speed), pixels


@pytest.mark.parametrize("speed", [10, 25, 40, 60, 120, 500])
def test_fast_car_cannot_pass_through_thin_wall(speed):
    vp, pixels = _car_before_wall(speed)
    vp.step(np.array([2]), pixels)        # accelerate straight at the wall
    assert not vp.alive[0], f"car at {speed} px/frame passed through a 20px wall"


def test_fast_car_in_open_space_survives():
    vp, pixels = _car_before_wall(60)
    pixels[:] = 0                         # no wall
    for _ in range(5):
        vp.step(np.array([2]), pixels)
    assert vp.alive[0]


def test_fast_car_near_but_parallel_to_wall_survives():
    """The swept test must not over-detect: driving alongside a wall is fine."""
    H, W = 200, 2000
    pixels = np.zeros((H, W), dtype=np.uint8)
    pixels[:60, :] = 255                  # wall above, car's top edge at y=70 (10px gap)
    vp = VectorizedPhysics([100, 70], 0, W, H, [], speeds=80)
    for _ in range(10):
        vp.step(np.array([2]), pixels)
    assert vp.alive[0]


# ---------------------------------------------------------------------------
# Control seam: human drivers use the same rules with their own handling
# ---------------------------------------------------------------------------

def test_advance_without_collisions_or_starvation():
    pixels = np.full((200, 400), 255, dtype=np.uint8)                 # all wall
    vp = VectorizedPhysics([50, 50], 0, 400, 200, [[390, 0, 390, 200]])
    for _ in range(400):
        vp.advance(pixels, collisions=False, starvation=False)
        vp.speed[0] = 0.5                                             # analog speed set by the driver
    assert vp.alive[0] and vp.frames_since_cp[0] > 300


def test_reversing_counts_as_distance_and_moves_backwards():
    vp = VectorizedPhysics([500, 100], 0, 1000, 200, [], speeds=-4.0)
    vp.advance(np.zeros((200, 1000), dtype=np.uint8))
    assert vp.x[0] == 496 and vp.driven_distance[0] == 4


def test_step_is_actions_then_advance():
    pixels = np.zeros((1000, 1000), dtype=np.uint8)
    a = VectorizedPhysics([[500, 500]] * 4, 0, 1000, 1000, [[700, 0, 700, 1000]])
    b = VectorizedPhysics([[500, 500]] * 4, 0, 1000, 1000, [[700, 0, 700, 1000]])
    choices = np.array([0, 1, 2, 3])
    for _ in range(30):
        a.step(choices, pixels)
        b.apply_actions(choices)
        b.advance(pixels)
    for name in ("x", "y", "angle", "speed", "alive", "cp_index", "frames_since_cp", "speed_penalty"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
