import json

import numpy as np
import pygame
import pytest

from src.render.car import Car
from src.render.track import Track


def _load_tool(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, f"tools/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_auto_import_mask_matches_per_pixel_rule():
    auto_import = _load_tool("auto_import")
    pygame.init()
    surf = pygame.Surface((40, 30), pygame.SRCALPHA)
    rng = np.random.default_rng(0)
    for x in range(40):
        for y in range(30):
            surf.set_at((x, y), tuple(int(v) for v in rng.integers(0, 256, 4)))
    mask = auto_import.build_track_mask(surf)
    for x in range(40):
        for y in range(30):
            r, g, b, a = surf.get_at((x, y))
            assert mask[x, y] == ((r + g + b) / 3 < 128 and a > 0)


def test_auto_import_generates_checkpoints_across_road():
    auto_import = _load_tool("auto_import")
    mask = np.zeros((600, 200), dtype=bool)
    mask[:, 60:140] = True                       # horizontal road, y in [60, 140)
    cps = auto_import.generate_checkpoints(mask, [(50, 100), (300, 100), (550, 100)])
    assert len(cps) >= 3
    for x1, y1, x2, y2 in cps:
        assert abs(x1 - x2) <= 1                  # perpendicular to the road
        assert {min(y1, y2), max(y1, y2)} == {59, 140}   # first wall pixel on each side


def test_validate_track_flags_bad_start(tmp_path):
    validate_track = _load_tool("validate_track")
    pygame.init()
    surf = pygame.Surface((400, 400))
    surf.fill((255, 255, 255))
    pygame.draw.rect(surf, (0, 0, 0), (100, 100, 200, 200))
    img = tmp_path / "t.bmp"
    pygame.image.save(surf, str(img))
    cps = tmp_path / "c.json"
    cps.write_text(json.dumps([[250, 100, 250, 300], [150, 100, 150, 300]]))
    good = {"image": str(img), "checkpoints": str(cps), "start_pos": [150, 200], "start_angle": 0}
    errors, _ = validate_track.validate("t", good)
    assert errors == []
    bad = dict(good, start_pos=[105, 200])       # overlaps the left wall
    errors, _ = validate_track.validate("t", bad)
    assert any("overlaps a wall" in e for e in errors)


@pytest.mark.skipif(not pygame.image.get_extended(), reason="pygame built without PNG support")
def test_all_configured_tracks_have_valid_start():
    validate_track = _load_tool("validate_track")
    pygame.init()
    with open("config/track_config.json") as f:
        tracks = json.load(f)["tracks"]
    for key, entry in tracks.items():
        errors, _ = validate_track.validate(key, entry)
        assert not errors, (key, errors)


def test_human_car_scores_checkpoints():
    """Regression: manual mode never advanced checkpoints, so its fitness never grew."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("play", "play.py")
    play = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(play)
    pygame.init()
    surf = pygame.Surface((1000, 1000))
    surf.fill((0, 0, 0))
    track = Track(1000, 1000)
    car = play.HumanCar([100, 100], track, [[200, 0, 200, 300]])
    car.angle = 0
    car.speed = 10
    for _ in range(12):
        car.update(surf)
    assert car.current_checkpoint_index == 1
    assert car.get_reward() > 0
    assert len(car.sensors) == len(Car.SENSOR_ANGLES)


# Regression: re-saving a track from auto_import / manual_checkpoint_tool replaced the
# whole config entry, silently dropping its collision ``mask`` and tuned ``max_frames``.
_EXISTING = {"name": "My Track", "image": "assets/tracks/foo.png", "mask": "assets/tracks/foo_mask.png",
             "checkpoints": "data/tracks/foo.json", "max_frames": 9000,
             "start_pos": [1, 1], "start_angle": 45}


def _write_config(tmp_path, key):
    (tmp_path / "config").mkdir(exist_ok=True)
    cfg = {"current_track": "other", "tracks": {"other": {"name": "Other"}, key: dict(_EXISTING)}}
    (tmp_path / "config" / "track_config.json").write_text(json.dumps(cfg))


def _read_entry(tmp_path, key):
    cfg = json.loads((tmp_path / "config" / "track_config.json").read_text())
    assert list(cfg["tracks"]) == ["other", key]          # order (= track ids) unchanged
    assert cfg["current_track"] == "other"
    return cfg["tracks"][key]


def test_auto_import_resave_keeps_mask_and_max_frames(tmp_path, monkeypatch):
    auto_import = _load_tool("auto_import")
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, "foo")
    (tmp_path / "assets" / "tracks").mkdir(parents=True)
    (tmp_path / "assets" / "tracks" / "foo.png").write_bytes(b"png")
    idx = auto_import.save_track("assets/tracks/foo.png", [(10, 20), (110, 20)], [[50, 0, 50, 40]])
    entry = _read_entry(tmp_path, "foo")
    assert idx == 1
    assert entry["mask"] == _EXISTING["mask"]
    assert entry["max_frames"] == 9000
    assert entry["name"] == "My Track"
    assert entry["start_pos"] == [10, 20] and entry["start_angle"] == 0      # updated
    assert json.loads((tmp_path / "data" / "tracks" / "foo.json").read_text()) == [[50, 0, 50, 40]]


def test_auto_import_new_track_gets_defaults(tmp_path, monkeypatch):
    auto_import = _load_tool("auto_import")
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, "foo")
    (tmp_path / "bar.png").write_bytes(b"png")
    auto_import.save_track("bar.png", [(0, 0), (0, -100)], [[0, 0, 1, 1]])
    cfg = json.loads((tmp_path / "config" / "track_config.json").read_text())
    entry = cfg["tracks"]["bar"]
    assert entry == {"name": "Bar", "image": "assets/tracks/bar.png", "checkpoints": "data/tracks/bar.json",
                     "max_frames": 7200, "start_pos": [0, 0], "start_angle": 90}


def test_manual_checkpoint_tool_resave_keeps_mask_and_max_frames(tmp_path, monkeypatch):
    import collections
    import sys
    from unittest.mock import patch
    tool = _load_tool("manual_checkpoint_tool")
    pygame.init()
    img = tmp_path / "foo.bmp"
    pygame.image.save(pygame.Surface((800, 600)), str(img))
    monkeypatch.chdir(tmp_path)
    _write_config(tmp_path, "foo")
    events = [
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, {'button': 1})],
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, {'button': 1})],
        [pygame.event.Event(pygame.KEYDOWN, {'key': pygame.K_RETURN})],
    ]
    mouse = iter([(300, 300)] * 2 + [(500, 300)] * 100)
    with patch('pygame.key.get_pressed', return_value=collections.defaultdict(bool)), \
         patch('pygame.mouse.get_pos', side_effect=lambda: next(mouse)), \
         patch('pygame.event.get', side_effect=events), \
         patch.object(sys, 'argv', ['manual_checkpoint_tool.py', str(img)]):
        with pytest.raises(SystemExit):
            tool.main()
    entry = _read_entry(tmp_path, "foo")
    assert entry["mask"] == _EXISTING["mask"]
    assert entry["max_frames"] == 9000
    assert entry["name"] == "My Track"
    assert entry["image"] == str(img) and entry["start_angle"] == 0         # updated
