"""src/track_geometry.py, and the track editor built on it."""

import importlib.util
import json
import math

import numpy as np
import pygame
import pytest

from src.track_geometry import (SPAWN_BEHIND_PX, checkpoint_across, checkpoint_midpoint, checkpoints_along,
                                heading_deg, normal_at, ray_to_road_edge, spawn_behind)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, f"tools/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("p1, angle", [((10, 0), 0), ((0, -10), 90), ((-10, 0), 180), ((0, 10), -90)])
def test_heading_is_ccw_with_screen_y_down(p1, angle):
    assert heading_deg((0, 0), p1) == pytest.approx(angle)


def test_spawn_behind_is_before_the_checkpoint_along_the_heading():
    cp = [100, 0, 100, 200]                               # vertical line at x=100
    assert checkpoint_midpoint(cp) == (100, 100)
    assert spawn_behind(cp, 0) == pytest.approx((100 - SPAWN_BEHIND_PX, 100))   # heading +x: spawn left of it
    assert spawn_behind(cp, 180, 10) == pytest.approx((110, 100))
    x, y = spawn_behind([0, 50, 200, 50], 90, 25)       # heading up: spawn below the line
    assert (x, y) == pytest.approx((100, 75))


def test_ray_and_checkpoint_across_a_corridor():
    road = np.zeros((200, 300), dtype=bool)
    road[60:140, :] = True                                # horizontal corridor, rows 60..139
    assert ray_to_road_edge(road, 50, 100, 0, -1) == 41   # first wall row is 59
    assert ray_to_road_edge(road, 50, 100, 0, 1) == 40    # first wall row is 140
    assert ray_to_road_edge(road, 50, 100, 1, 0, limit=30) == 30
    normal = normal_at((40, 100), (60, 100))              # driving +x: left-hand normal (0, 1) in screen coords
    assert normal == pytest.approx((0.0, 1.0))
    assert checkpoint_across((50, 100), normal, road) == [50, 140, 50, 59]
    assert checkpoint_across((50, 100), normal, half_width=10) == [50, 110, 50, 90]
    assert normal_at((5, 5), (5, 5)) is None


def test_checkpoints_along_a_polyline():
    points = [(x, 100.0) for x in range(0, 1001, 10)]     # straight line, 10 px samples
    cps = checkpoints_along(points, 150, half_width=20)
    assert [c[0] for c in cps] == list(range(150, 1000, 150))
    assert all(c[1] == 120 and c[3] == 80 for c in cps)  # perpendicular, 20 px each side


# ---------------------------------------------------------------------------
# Track editor (regression: it opened a window at import time, so nothing in it
# could be tested)
# ---------------------------------------------------------------------------

def test_editor_imports_without_a_window():
    pygame.quit()
    editor = _load("track_editor")
    assert not pygame.display.get_init()
    nodes = [(1000, 1000), (1500, 1000), (2000, 1200), (2500, 1600)]
    cps = editor.checkpoints_for(nodes, closed=False, road_width=85)
    assert len(cps) > 5
    first = cps[0]
    assert math.hypot(first[2] - first[0], first[3] - first[1]) == pytest.approx(2 * (85 + 30), abs=2)
    assert editor.start_fields(nodes) == {"start_pos": [1000, 1000], "start_angle": 0}
    assert editor.start_fields([]) == {}


def test_editor_main_loop_saves_a_track(tmp_path, monkeypatch):
    """Drive the real editor loop: place nodes, close the loop, save, quit."""
    editor = _load("track_editor")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "track_config.json").write_text(json.dumps({"tracks": {}}))
    monkeypatch.setattr(editor, "MAP_W", 3000)                # keep the rendered image small
    monkeypatch.setattr(editor, "MAP_H", 3000)

    clicks = [(200, 200), (600, 200), (600, 500), (200, 500)]
    script = [[pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1)] for _ in clicks]
    script += [[pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c)],
               [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s)],
               [pygame.event.Event(pygame.QUIT)]]
    positions = iter(clicks + [(0, 0)] * 10)
    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: next(positions))
    monkeypatch.setattr(pygame.event, "get", lambda: script.pop(0) if script else [pygame.event.Event(pygame.QUIT)])
    monkeypatch.setattr(pygame.display, "set_mode", lambda size: pygame.Surface(size))
    monkeypatch.setattr(pygame.display, "flip", lambda: None)
    editor.main()

    cps = json.loads((tmp_path / "data" / "tracks" / "custom.json").read_text())
    entry = json.loads((tmp_path / "config" / "track_config.json").read_text())["tracks"]["custom"]
    assert len(cps) > 4 and (tmp_path / "assets" / "tracks" / "custom.png").exists()
    assert entry["checkpoints"] == "data/tracks/custom.json" and entry["max_frames"] == 7200
    assert entry["start_angle"] == 0          # first node -> second node is +x
