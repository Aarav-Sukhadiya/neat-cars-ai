"""Opt-in training options: multi-track fitness, held-out evaluation, normalised inputs
with random tie-breaking, and random starts (see src/render/engine.py)."""

import csv
import json
import math
import os

import neat
import numpy as np
import pygame
import pytest

from src.ai.brain import PopulationBrain
from src.ai.vector_physics import pose_is_clear
from src.render.engine import Engine
from src.render.track import Track

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEAT_CONFIG = os.path.join(ROOT, "config", "neat_config.ini")


def _corridor(path, w, h, wall=40):
    surf = pygame.Surface((w, h))
    surf.fill((255, 255, 255))
    pygame.draw.rect(surf, (0, 0, 0), (wall, wall, w - 2 * wall, h - 2 * wall))
    pygame.image.save(surf, str(path))


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Three open tracks: a (train), b (train, different size and cps), c (held out)."""
    pygame.init()
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    _corridor(tmp_path / "a.bmp", 2000, 1000)
    _corridor(tmp_path / "b.bmp", 1600, 800)
    _corridor(tmp_path / "c.bmp", 4000, 400)
    (tmp_path / "a.json").write_text(json.dumps([[400, 300, 400, 700], [700, 300, 700, 700]]))
    (tmp_path / "b.json").write_text(json.dumps([[300, 200, 300, 600], [500, 200, 500, 600], [700, 200, 700, 600]]))
    (tmp_path / "c.json").write_text(json.dumps([[x, 60, x, 340] for x in range(300, 3800, 250)]))
    cfg = {"current_track": "a", "tracks": {
        "a": {"name": "A", "image": "a.bmp", "checkpoints": "a.json", "max_frames": 40,
              "start_pos": [200, 500], "start_angle": 0},
        "b": {"name": "B", "image": "b.bmp", "checkpoints": "b.json", "max_frames": 25,
              "start_pos": [150, 400], "start_angle": 0},
        "c": {"name": "C", "image": "c.bmp", "checkpoints": "c.json", "max_frames": 30,
              "start_pos": [150, 200], "start_angle": 0},
    }}
    (tmp_path / "config" / "track_config.json").write_text(json.dumps(cfg))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _population(n=24, seed=0):
    import random
    random.seed(seed)
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG)
    config.pop_size = n
    return neat.Population(config), config


def _capture_episodes(engine, monkeypatch):
    calls = []
    original = engine._run_episode

    def spy(genomes, config, spec, *args, **kwargs):
        r = original(genomes, config, spec, *args, **kwargs)
        calls.append((spec, kwargs.get("render", True), r))
        return r

    monkeypatch.setattr(engine, "_run_episode", spy)
    return calls


# ---------------------------------------------------------------------------
# Multi-track training
# ---------------------------------------------------------------------------

def test_multi_track_fitness_is_worst_track_lap_scaled_fitness(workdir, monkeypatch, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, train_track_ids=[0, 1])
    assert engine.memory.hall_of_fame_path == os.path.join("data", "hall_of_fame", "a+b.pkl")
    calls = _capture_episodes(engine, monkeypatch)
    pop, config = _population()
    engine.population = pop
    genomes = list(pop.population.items())
    engine.run_simulation(genomes, config)
    capsys.readouterr()

    assert engine.generation == engine.memory.prev_gen["gen"] == 1   # one generation, two episodes
    assert [spec.key for spec, _, _ in calls] == ["a", "b"]
    (sa, _, ra), (sb, _, rb) = calls
    assert sa.lap_scale == 2000.0 and sb.lap_scale == 3000.0
    per_track = np.stack([ra.fitness.astype(np.float64) / 2000.0, rb.fitness.astype(np.float64) / 3000.0])
    expected = per_track.min(axis=0) + 0.001 * per_track.mean(axis=0)     # worst track decides
    assert np.allclose([g.fitness for _, g in genomes], expected)
    assert max(g.fitness for _, g in genomes) > 0

    both = ra.alive & rb.alive
    assert engine.memory.prev_gen["survival_rate"] == pytest.approx(both.mean() * 100.0)
    assert os.path.exists(engine.memory.hall_of_fame_path)


def test_multi_track_gui_generation_renders(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=False, train_track_ids=[1, 0])
    pop, config = _population(8)
    engine.population = pop
    engine.run_simulation(list(pop.population.items()), config)
    capsys.readouterr()
    assert engine.track is engine.train_specs[1].track          # last episode's track is shown


@pytest.mark.parametrize("kwargs, match", [
    (dict(track_id=0, train_track_ids=[0, 1]), "not both"),
    (dict(train_track_ids=[0, 0]), "twice"),
    (dict(train_track_ids=[0, 1], eval_track_ids=[1]), "must not also be training"),
    (dict(train_track_ids=[0, 5]), "Invalid track id 5"),
])
def test_invalid_track_combinations(workdir, kwargs, match):
    with pytest.raises(ValueError, match=match):
        Engine(NEAT_CONFIG, False, 1, headless=True, **kwargs)


# ---------------------------------------------------------------------------
# Held-out evaluation
# ---------------------------------------------------------------------------

def test_held_out_evaluation_logs_and_never_changes_fitness(workdir, monkeypatch, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, track_id=0, eval_track_ids=[2], eval_every=1)
    pop, config = _population()
    engine.population = pop
    genomes = list(pop.population.items())
    seen = {}
    original = engine._evaluate

    def spy(gs, cfg, gen):
        seen["before"] = [g.fitness for _, g in gs]
        original(gs, cfg, gen)
        seen["after"] = [g.fitness for _, g in gs]

    monkeypatch.setattr(engine, "_evaluate", spy)
    calls = _capture_episodes(engine, monkeypatch)
    engine.run_simulation(genomes, config)
    capsys.readouterr()

    assert seen["before"] == seen["after"]
    eval_calls = [(spec.key, render, r) for spec, render, r in calls if spec.key == "c"]
    assert len(eval_calls) == 1 and eval_calls[0][1] is False      # not rendered
    assert len(eval_calls[0][2].fitness) == min(16, len(genomes))  # top genomes only
    res = engine.last_eval["tracks"]["c"]
    assert res["best_laps"] > 0 and 0 <= res["survival"] <= 100
    with open(os.path.join("data", "validation", "a.csv")) as f:
        rows = list(csv.reader(f))
    assert rows[0][:2] == ["generation", "track"] and rows[1][1] == "c"
    assert engine.track is engine.train_specs[0].track             # training track restored


# ---------------------------------------------------------------------------
# Normalised inputs + random tie-breaking
# ---------------------------------------------------------------------------

def test_normalized_inputs_reach_the_networks(workdir, monkeypatch, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, normalize_inputs=True, seed=1)
    assert engine.memory.hall_of_fame_path.endswith("a__norm.pkl")
    seen = []
    original = PopulationBrain._activate

    def spy(self, inputs, rows):
        seen.append(np.asarray(inputs)[rows])
        return original(self, inputs, rows)

    monkeypatch.setattr(PopulationBrain, "_activate", spy)
    pop, config = _population(8)
    engine.population = pop
    engine.run_simulation(list(pop.population.items()), config)
    capsys.readouterr()
    x = np.concatenate(seen)
    assert x.max() <= 1.0 and x.max() > 0.1


def test_raw_inputs_by_default(workdir, monkeypatch, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    seen = []
    original = PopulationBrain._activate

    def spy(self, inputs, rows):
        seen.append(np.asarray(inputs)[rows])
        return original(self, inputs, rows)

    monkeypatch.setattr(PopulationBrain, "_activate", spy)
    pop, config = _population(8)
    engine.population = pop
    engine.run_simulation(list(pop.population.items()), config)
    capsys.readouterr()
    assert np.concatenate(seen).max() > 100


# ---------------------------------------------------------------------------
# Random starts
# ---------------------------------------------------------------------------

def test_random_start_is_behind_a_random_checkpoint(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, track_id=2, random_start=True, seed=5)
    capsys.readouterr()
    spec = engine.train_specs[0]
    wall = spec.wall_pixels == 255
    firsts = set()
    for _ in range(30):
        pos, angle, cps = engine._episode_start(spec)
        k = spec.checkpoints.index(cps[0])
        assert cps == spec.checkpoints[k:] + spec.checkpoints[:k]       # rotated, same order
        cx, cy = pos[0] + 15, pos[1] + 15
        mid = ((cps[0][0] + cps[0][2]) / 2, (cps[0][1] + cps[0][3]) / 2)
        assert math.dist((cx, cy), mid) == pytest.approx(40, abs=1)
        heading = (math.cos(math.radians(360 - angle)), math.sin(math.radians(360 - angle)))
        to_cp = ((mid[0] - cx) / 40, (mid[1] - cy) / 40)
        assert heading[0] * to_cp[0] + heading[1] * to_cp[1] > 0.99       # facing the checkpoint
        assert pose_is_clear(wall, cx, cy, angle, 40)
        firsts.add(k)
    assert len(firsts) > 5

    again = Engine(NEAT_CONFIG, False, 1, headless=True, track_id=2, random_start=True, seed=5)
    capsys.readouterr()
    first = Engine(NEAT_CONFIG, False, 1, headless=True, track_id=2, random_start=True, seed=5)
    capsys.readouterr()
    assert [again._episode_start(again.train_specs[0])[1:] for _ in range(5)] == \
           [first._episode_start(first.train_specs[0])[1:] for _ in range(5)]


def test_fixed_start_without_the_flag(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, track_id=2)
    capsys.readouterr()
    spec = engine.train_specs[0]
    assert engine._episode_start(spec) == (spec.start_pos, spec.start_angle, spec.checkpoints)


def test_random_start_generation_runs_and_scores(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, track_id=2, random_start=True, seed=2)
    pop, config = _population(16)
    engine.population = pop
    genomes = list(pop.population.items())
    engine.run_simulation(genomes, config)
    capsys.readouterr()
    assert max(g.fitness for _, g in genomes) > 0


def test_cli_track_list_parsing():
    import importlib.util
    spec = importlib.util.spec_from_file_location("main_mod", os.path.join(ROOT, "main.py"))
    main_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main_mod)
    assert main_mod._id_list("4,5, 6") == [4, 5, 6]
    import argparse
    with pytest.raises(argparse.ArgumentTypeError):
        main_mod._id_list("4,x")
    with pytest.raises(argparse.ArgumentTypeError):
        main_mod._id_list(" , ")


def test_a_one_track_specialist_does_not_beat_an_all_rounder(workdir, capsys):
    """Regression: with the mean over tracks, a brain doing 50 laps on the easy track and
    crashing at once elsewhere outscored brains that were decent on every track."""
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, train_track_ids=[0, 1])
    capsys.readouterr()
    sa, sb = engine.train_specs
    specialist = (np.array([50.0 * sa.lap_scale]), np.array([0.1 * sb.lap_scale]))
    all_rounder = (np.array([0.8 * sa.lap_scale]), np.array([0.8 * sb.lap_scale]))
    score = lambda pair: engine._combine_track_fitness(list(pair))[0]
    assert score(all_rounder) > score(specialist)


# ---------------------------------------------------------------------------
# Reference car: a fixed brain driven next to the population, never part of it
# ---------------------------------------------------------------------------

def test_reference_brain_is_driven_but_never_changes_the_population(workdir, capsys):
    import copy
    import pickle
    from src.render.displays import Frame, TerminalDisplay

    pop, _ = _population(8)
    reference = copy.deepcopy(next(iter(pop.population.values())))
    reference.fitness = None
    (workdir / "ref.pkl").write_bytes(pickle.dumps(reference))

    def generation(reference_brain):
        engine = Engine(NEAT_CONFIG, False, 1, headless=True, train_track_ids=[0, 1],
                        reference_brain=reference_brain, data_dir=f"data_{reference_brain is None}")
        p, config = _population(8)                    # seeded: the same genomes both times
        engine.population = p
        genomes = list(p.population.items())
        engine.run_simulation(genomes, config)
        return engine, [g.fitness for _, g in genomes]

    plain, plain_fits = generation(None)
    with_ref, ref_fits = generation(str(workdir / "ref.pkl"))
    capsys.readouterr()
    assert plain.last_reference is None
    assert ref_fits == plain_fits                                    # population untouched
    tracks = with_ref.last_reference["tracks"]
    assert with_ref.last_reference["gen"] == 1 and list(tracks) == ["a", "b"]
    assert {"laps", "survived", "best_laps", "best_survived", "fitness", "best_fitness"} <= set(tracks["a"])
    assert pickle.loads((workdir / "ref.pkl").read_bytes()).fitness is None   # the file is never modified

    class _FakeFrame:      # enough of a Frame for the dashboard text
        pass
    frame = _FakeFrame()
    frame.car_ai = type("C", (), {"cars": [0], "remaining_cars": 0, "best_fitness": 0.0, "best_index": -1,
                                  "vector_physics": type("V", (), {"alive": np.zeros(1, bool),
                                                                   "speed": np.zeros(1)})()})()
    frame.frames_left, frame.max_frames, frame.median_fitness = 0, 1, 0.0
    assert "REFERENCE CAR (ref.pkl" in TerminalDisplay(with_ref).render(frame)


def test_missing_reference_brain_is_a_clear_error(workdir):
    with pytest.raises(FileNotFoundError):
        Engine(NEAT_CONFIG, False, 1, headless=True, reference_brain="nope.pkl")


def test_gui_shows_the_reference_car_and_f_toggles_the_camera(workdir, monkeypatch, capsys):
    import pickle
    from src.render import displays

    pop, config = _population(8)
    (workdir / "ref.pkl").write_bytes(pickle.dumps(next(iter(pop.population.values()))))
    engine = Engine(NEAT_CONFIG, False, 1, headless=False, reference_brain=str(workdir / "ref.pkl"))
    drawn = []
    original = displays.WindowDisplay._draw_reference
    monkeypatch.setattr(displays.WindowDisplay, "_draw_reference",
                        lambda self, screen, cam, ref_ai: drawn.append(ref_ai) or original(self, screen, cam, ref_ai))
    engine.population = pop
    engine.run_simulation(list(pop.population.items()), config)
    capsys.readouterr()
    assert drawn and all(len(r.cars) == 1 for r in drawn)       # the gold REF car was drawn every frame
    assert not engine.follow_reference
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_f))
    engine.handle_events()
    assert engine.follow_reference
