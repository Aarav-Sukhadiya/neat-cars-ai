"""Tests for tools/generate_tracks.py: generated tracks must be valid and drivable."""

import importlib.util
import json
import math
import struct
import zlib

import numpy as np
import pytest

from src.ai.vector_physics import VectorizedPhysics
from src.render.car import Car
from src.render.track import Track


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(name, f"tools/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = _load_tool("generate_tracks")
validate_track = _load_tool("validate_track")

CASES = [("easy", 1), ("medium", 3), ("medium", 4), ("hard", 5), ("hard", 6), ("hard", 11)]


@pytest.fixture(scope="module", params=CASES, ids=[f"{d}-{s}" for d, s in CASES])
def track(request):
    difficulty, seed = request.param
    return difficulty, gen.generate_track(seed, difficulty)


def test_generation_is_deterministic():
    a = gen.generate_track(7, "medium")
    b = gen.generate_track(7, "medium")
    assert a["checkpoints"] == b["checkpoints"] and a["start_pos"] == b["start_pos"]


def test_checkpoints_follow_the_rules(track):
    difficulty, t = track
    road, cps, cl = t["road"], t["checkpoints"], t["centreline"]
    assert len(cps) >= 20
    mids = [((a[0] + a[2]) / 2, (a[1] + a[3]) / 2) for a in cps]
    for i, (a, m) in enumerate(zip(cps, mids)):
        k = int(np.argmin(np.hypot(cl[:, 0] - m[0], cl[:, 1] - m[1])))
        hw = t["half_widths"][k]
        assert math.dist(m, cl[k]) < 6, f"checkpoint {i} is not centred on the road"
        assert abs(math.hypot(a[2] - a[0], a[3] - a[1]) - 2 * hw) < 12, f"checkpoint {i} is not wall to wall"
        j = (i + 1) % len(cps)
        assert math.dist(m, mids[j]) < 400, f"gap {i}->{j} too long"
        if j != 0:
            assert not validate_track._segments_cross(a, cps[j]), f"checkpoints {i} and {j} cross"


def test_start_pose_is_clear_and_before_checkpoint_0(track):
    _, t = track
    wall = ~t["road"]
    sx, sy = t["start_pos"]
    r = math.radians(360 - t["start_angle"])
    c, s = math.cos(r), math.sin(r)
    for dx in (-15, 15):
        for dy in (-15, 15):
            assert not validate_track._is_wall(wall, sx + dx * c - dy * s, sy + dx * s + dy * c)
    d0 = Car.distance_to_line((sx, sy), t["checkpoints"][0][:2], t["checkpoints"][0][2:])
    assert 100 < d0 < 200


def test_obstacles_and_width_variation_match_the_preset(track):
    difficulty, t = track
    preset = gen.PRESETS[difficulty]
    lo, hi = preset["obstacles"]
    assert lo <= len(t["obstacles"]) <= hi
    if difficulty != "easy":
        assert len(t["obstacles"]) >= 1
        assert t["half_widths"].max() - t["half_widths"].min() > 15
    for x, y, r in t["obstacles"]:
        assert not t["road"][y, x], "obstacle centre must be wall"


def test_a_simple_driver_completes_a_lap(track):
    """End to end: steer at the guide line (centreline swerving through each obstacle's
    gap) 100 px ahead, at minimum speed, through the real physics. Every checkpoint must
    be crossed without crashing or starving."""
    _, t = track
    pixels = np.where(t["road"], 0, 255).astype(np.uint8)
    h, w = pixels.shape
    Car.DEFAULT_ANGLE, saved = t["start_angle"], Car.DEFAULT_ANGLE
    try:
        car = Car([t["start_pos"][0] - 15, t["start_pos"][1] - 15], Track(1, 1))
    finally:
        Car.DEFAULT_ANGLE = saved
    vp = VectorizedPhysics([car], w, h, t["checkpoints"])
    cl = t["guide"]
    n_cps = len(t["checkpoints"])
    for _ in range(20000):
        i = int(np.argmin(np.hypot(cl[:, 0] - vp.cx[0], cl[:, 1] - vp.cy[0])))
        tx, ty = cl[(i + 20) % len(cl)]
        want = math.degrees(math.atan2(-(ty - vp.cy[0]), tx - vp.cx[0]))
        err = (want - vp.angle[0] + 180) % 360 - 180
        choice = 0 if err > 4 else 1 if err < -4 else 3
        vp.step(np.array([choice]), pixels)
        assert vp.alive[0], f"crashed after {vp.cp_index[0]}/{n_cps} checkpoints"
        if vp.cp_index[0] >= n_cps + 1:           # full lap and back over checkpoint 0
            break
    assert vp.cp_index[0] >= n_cps + 1


def test_png_writer_roundtrip(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 256, (7, 5, 3), dtype=np.uint8)
    path = tmp_path / "t.png"
    gen.write_png(str(path), rgb)
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (5, 7)
    idat_len = struct.unpack(">I", data[33:37])[0]
    raw = zlib.decompress(data[41:41 + idat_len])
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(7, 1 + 5 * 3)
    assert (rows[:, 0] == 0).all()
    assert np.array_equal(rows[:, 1:].reshape(7, 5, 3), rgb)


def test_save_registers_track_without_clobbering(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "track_config.json").write_text(
        json.dumps({"current_track": "a", "tracks": {"a": {"name": "A"}}}))
    t = gen.generate_track(2, "easy", size=4000)
    idx = gen.save_track("gen_easy_2", "Generated Easy 2", t)
    cfg = json.loads((tmp_path / "config" / "track_config.json").read_text())
    assert idx == 1 and list(cfg["tracks"]) == ["a", "gen_easy_2"] and cfg["current_track"] == "a"
    e = cfg["tracks"]["gen_easy_2"]
    assert e["start_pos"] == t["start_pos"] and e["start_angle"] == t["start_angle"]
    assert 3600 <= e["max_frames"] <= 10800
    assert json.loads((tmp_path / e["checkpoints"]).read_text()) == t["checkpoints"]
    assert (tmp_path / e["image"]).read_bytes()[:4] == b"\x89PNG"
