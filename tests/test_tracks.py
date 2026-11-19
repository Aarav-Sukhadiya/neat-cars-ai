"""Tests for src/tracks.py: the track catalog, loaded tracks and the wall rule."""

import json
import os

import numpy as np
import pygame
import pytest

from src.render.car import Car
from src.tracks import (DEFAULT_MAX_FRAMES, DEFAULT_START_ANGLE, TrackCatalog, TrackError,
                        is_wall_color, load_entry, track_help, wall_map)


def _image(path, color, size=(100, 80)):
    pygame.init()
    surf = pygame.Surface(size)
    surf.fill(color)
    pygame.image.save(surf, str(path))
    return str(path)


@pytest.fixture
def catalog_path(tmp_path):
    road = _image(tmp_path / "road.bmp", (0, 0, 0))
    cps = tmp_path / "cps.json"
    cps.write_text(json.dumps([[10, 0, 10, 80], [50, 0, 50, 80]]))
    cfg = {"current_track": "b", "tracks": {
        "a": {"name": "Track A", "image": road, "start_pos": [40, 40]},
        "b": {"image": road, "checkpoints": str(cps), "start_pos": [30, 40],
              "start_angle": 90, "max_frames": 50},
    }}
    path = tmp_path / "track_config.json"
    path.write_text(json.dumps(cfg))
    return str(path)


# ---------------------------------------------------------------------------
# Wall rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("color, wall", [
    ((255, 255, 255), True), ((255, 0, 0), True), ((201, 0, 0), True),
    ((200, 200, 200), False), ((0, 0, 0), False), ((150, 150, 150), False), ((0, 0, 255), False),
])
def test_wall_rule_is_red_above_200(color, wall):
    assert is_wall_color(color) == wall
    pygame.init()
    surf = pygame.Surface((3, 2))
    surf.fill(color)
    pixels = wall_map(surf)
    assert pixels.shape == (2, 3) and pixels.flags["C_CONTIGUOUS"]
    assert np.all(pixels == (255 if wall else 0))


# ---------------------------------------------------------------------------
# Loading entries
# ---------------------------------------------------------------------------

def test_load_entry_resolves_fields_and_defaults(tmp_path):
    road = _image(tmp_path / "road.bmp", (0, 0, 0))
    t = load_entry("k", {"image": road, "start_pos": [40, 30]})
    assert (t.name, t.image_path, t.mask_path) == ("k", road, road)
    assert t.checkpoints == [] and t.checkpoints_path is None
    assert t.max_frames == DEFAULT_MAX_FRAMES == 7200
    assert t.start_angle == DEFAULT_START_ANGLE == 0
    assert (t.width, t.height) == (100, 80)
    assert t.start_centre == (40, 30)
    assert t.start_pos == [40 - Car.CAR_SIZE_X / 2, 30 - Car.CAR_SIZE_Y / 2]   # top-left
    assert t.lap_scale == 1.0


def test_mask_is_used_for_walls_and_image_for_rendering(tmp_path):
    """Regression: manual mode ignored ``mask`` and collided with the visual image."""
    visual = _image(tmp_path / "v.bmp", (255, 0, 0))      # red decoration...
    mask = _image(tmp_path / "m.bmp", (0, 0, 0))          # ...that is road
    t = load_entry("k", {"image": visual, "mask": mask, "start_pos": [10, 10]})
    assert t.track.surface.get_at((5, 5))[:3] == (255, 0, 0)
    assert t.track.mask_surface.get_at((5, 5))[:3] == (0, 0, 0)
    assert not t.wall_pixels.any()

    no_mask = load_entry("k", {"image": visual, "start_pos": [10, 10]})
    assert no_mask.wall_pixels.all()                      # defaults to the image: all wall


def test_wall_pixels_are_computed_once(tmp_path):
    t = load_entry("k", {"image": _image(tmp_path / "r.bmp", (0, 0, 0)), "start_pos": [10, 10]})
    assert t.wall_pixels is t.wall_pixels


@pytest.mark.parametrize("missing", ["image", "start_pos"])
def test_required_fields(tmp_path, missing):
    entry = {"image": _image(tmp_path / "r.bmp", (0, 0, 0)), "start_pos": [10, 10]}
    del entry[missing]
    with pytest.raises(TrackError, match=missing):
        load_entry("k", entry)


def test_missing_files_fail_loudly(tmp_path):
    road = _image(tmp_path / "r.bmp", (0, 0, 0))
    with pytest.raises(TrackError, match="nope.bmp"):
        load_entry("k", {"image": str(tmp_path / "nope.bmp"), "start_pos": [10, 10]})
    with pytest.raises(TrackError, match="nomask.bmp"):
        load_entry("k", {"image": road, "mask": str(tmp_path / "nomask.bmp"), "start_pos": [10, 10]})
    with pytest.raises(TrackError, match="nocps.json"):
        load_entry("k", {"image": road, "checkpoints": str(tmp_path / "nocps.json"), "start_pos": [10, 10]})


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

def test_catalog_ids_keys_and_current(catalog_path):
    catalog = TrackCatalog(catalog_path)
    assert catalog.keys == ["a", "b"]
    assert catalog.keys_for([1, 0]) == ["b", "a"]
    assert catalog.load_current().key == "b"
    b = catalog.load("b")
    assert (b.start_angle, b.max_frames, len(b.checkpoints), b.lap_scale) == (90, 50, 2, 2000.0)
    with pytest.raises(TrackError, match="0-1"):
        catalog.key_for(2)
    with pytest.raises(TrackError):
        catalog.load("zzz")


def test_catalog_help_text(catalog_path, tmp_path):
    assert TrackCatalog(catalog_path).help_text() == "Track ID: 0=Track A, 1=b"
    assert track_help(str(tmp_path / "absent.json"), fallback="x") == "x"


def test_missing_or_broken_config_raises(tmp_path):
    with pytest.raises(TrackError):
        TrackCatalog(str(tmp_path / "absent.json"))
    (tmp_path / "bad.json").write_text("{nope")
    with pytest.raises(TrackError):
        TrackCatalog(str(tmp_path / "bad.json"))


def test_unknown_current_track_raises(catalog_path):
    cfg = json.loads(open(catalog_path).read())
    cfg["current_track"] = "gone"
    with open(catalog_path, "w") as f:
        json.dump(cfg, f)
    with pytest.raises(TrackError, match="gone"):
        TrackCatalog(catalog_path).load_current()


def test_every_configured_track_loads():
    catalog = TrackCatalog()
    for key in catalog.keys:
        if not pygame.image.get_extended():
            pytest.skip("pygame built without PNG support")
        t = catalog.load(key)
        assert t.checkpoints and t.wall_pixels.shape == (t.height, t.width)


def test_set_current_and_unregister(catalog_path, tmp_path):
    from src.tracks import set_current_track, unregister_track
    set_current_track("a", catalog_path)
    assert TrackCatalog(catalog_path).current_key == "a"
    with pytest.raises(TrackError):
        set_current_track("zzz", catalog_path)

    entry = unregister_track("a", catalog_path)               # shared image: never deleted
    catalog = TrackCatalog(catalog_path)
    assert entry["name"] == "Track A" and catalog.keys == ["b"] and catalog.current_key == "b"
    assert os.path.exists(entry["image"])

    unregister_track("b", catalog_path, delete_files=True)    # last user of its files: deleted
    assert TrackCatalog(catalog_path).keys == [] and not os.path.exists(entry["image"])
    assert not os.path.exists(tmp_path / "cps.json")
    with pytest.raises(TrackError):
        unregister_track("b", catalog_path)
