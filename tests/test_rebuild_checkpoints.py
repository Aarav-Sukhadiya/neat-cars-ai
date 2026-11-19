"""tools/rebuild_checkpoints.py, the centreline tracer, and the validator's checkpoint checks."""

import importlib.util
import json
import math

import numpy as np
import pygame
import pytest

from src.track_geometry import resample_loop, trace_loop


def _load(name):
    spec = importlib.util.spec_from_file_location(name, f"tools/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ring_track(tmp_path, branch=False, obstacle=False):
    """A 1000x1000 ring road (radius 300..380 around the centre), spawn on the left heading up."""
    pygame.init()
    surf = pygame.Surface((1000, 1000))
    surf.fill((255, 255, 255))
    pygame.draw.circle(surf, (0, 0, 0), (500, 500), 380)
    pygame.draw.circle(surf, (255, 255, 255), (500, 500), 300)
    if branch:                                   # a wide dead-end spur off the top of the ring
        pygame.draw.rect(surf, (0, 0, 0), (420, 0, 160, 140))
    if obstacle:
        pygame.draw.circle(surf, (255, 255, 255), (500, 160), 15)
    img = tmp_path / "ring.bmp"
    pygame.image.save(surf, str(img))
    cps = tmp_path / "ring.json"
    cps.write_text(json.dumps([[0, 0, 1, 1]] * 3))                     # garbage to be replaced
    cfg = tmp_path / "track_config.json"
    cfg.write_text(json.dumps({"current_track": "ring", "tracks": {"ring": {
        "image": str(img), "checkpoints": str(cps), "start_pos": [160, 500], "start_angle": 90}}}))
    return cfg, cps


def test_trace_loop_follows_a_ring(tmp_path):
    pygame.init()
    surf = pygame.Surface((1000, 1000))
    surf.fill((255, 255, 255))
    pygame.draw.circle(surf, (0, 0, 0), (500, 500), 380)
    pygame.draw.circle(surf, (255, 255, 255), (500, 500), 300)
    road = pygame.surfarray.array3d(surf)[:, :, 0].T < 128
    c, length = resample_loop(trace_loop(road, (160, 500), 90), 5.0)
    assert length == pytest.approx(2 * math.pi * 340, rel=0.03)        # the road's centre circle
    radii = np.hypot(c[:, 0] - 500, c[:, 1] - 500)
    assert np.all(np.abs(radii - 340) < 6)


def test_rebuild_writes_validated_checkpoints_and_keeps_a_backup(tmp_path, capsys):
    rb = _load("rebuild_checkpoints")
    cfg, cps = _ring_track(tmp_path)
    old = cps.read_text()
    rb.main(["0", "--config", str(cfg)])
    new = json.loads(cps.read_text())
    assert len(new) == 13                         # 2136 px loop: first at 150 px, every 150, last 75 px clear
    assert (tmp_path / "ring.json.bak").read_text() == old
    v = _load("validate_track")
    errors, warnings = v.validate("ring", json.loads(cfg.read_text())["tracks"]["ring"])
    assert errors == [] and warnings == []
    first = new[0]                                # ahead of the spawn (heading up = towards smaller y)
    assert (first[1] + first[3]) / 2 < 500 - 100
    assert "covering 100%" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    rb = _load("rebuild_checkpoints")
    cfg, cps = _ring_track(tmp_path)
    old = cps.read_text()
    rb.main(["0", "--config", str(cfg), "--dry-run"])
    assert cps.read_text() == old and not (tmp_path / "ring.json.bak").exists()
    assert not (tmp_path / "ring.json.new").exists()


def test_refuses_when_the_trace_skips_part_of_the_road(tmp_path):
    rb = _load("rebuild_checkpoints")
    cfg, cps = _ring_track(tmp_path, branch=True)
    old = cps.read_text()
    with pytest.raises(SystemExit, match="skips|Could not trace"):
        rb.main(["0", "--config", str(cfg)])
    assert cps.read_text() == old


def test_validator_notes_obstacles_instead_of_warning(tmp_path):
    v = _load("validate_track")
    road = np.zeros((100, 300), dtype=bool)
    road[20:80, :] = True                          # horizontal road, walls above and below
    wall = ~road
    assert v.checkpoint_road(wall, [50, 20, 50, 79]) == "road"
    obstacle = wall.copy()
    obstacle[45:56, 145:156] = True                # an obstacle in the middle of the road
    assert v.checkpoint_road(obstacle, [150, 20, 150, 79]) == "obstacle"
    assert v.checkpoint_road(wall, [150, 0, 150, 30]) == "one-sided"   # midpoint in the top wall
    assert v.checkpoint_road(wall, [150, 0, 150, 15]) == "no-road"
