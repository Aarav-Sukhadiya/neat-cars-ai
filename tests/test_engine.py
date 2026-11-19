"""Engine tests on a synthetic track inside a temp directory.

The Engine uses relative paths (config/, data/), so each test chdirs into a temp
dir: the real data/ and config files are never touched.
"""

import json
import os
import pickle

import neat
import pygame
import pytest

from src.ai.car_ai import CarAI
from src.render.car import Car
from src.ai.run_memory import HALL_OF_FAME_SIZE
from src.render.engine import Engine, StagnationTermination, SuccessTermination
from src.tracks import TrackError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEAT_CONFIG = os.path.join(ROOT, "config", "neat_config.ini")


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A 2000x1000 track: white border wall, black open interior, one far checkpoint."""
    pygame.init()
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    surf = pygame.Surface((2000, 1000))
    surf.fill((255, 255, 255))
    pygame.draw.rect(surf, (0, 0, 0), (50, 50, 1900, 900))
    pygame.image.save(surf, str(tmp_path / "track.bmp"))
    with open(tmp_path / "cps.json", "w") as f:
        json.dump([[800, 400, 800, 600]], f)
    cfg = {
        "current_track": "open",
        "tracks": {
            "other": {"image": "missing.bmp", "checkpoints": "cps.json", "start_pos": [200, 500]},
            "open": {"name": "Open", "image": "track.bmp", "checkpoints": "cps.json",
                     "max_frames": 30, "start_pos": [200, 500], "start_angle": 0},
        },
    }
    with open(tmp_path / "config" / "track_config.json", "w") as f:
        json.dump(cfg, f)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _population(n=12):
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG)
    config.pop_size = n
    pop = neat.Population(config)
    return pop, config


def _run_generation(engine, pop, config):
    engine.population = pop
    engine.run_simulation(list(pop.population.items()), config)


def test_track_id_none_uses_current_track(workdir):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    assert engine.track_image_path == "track.bmp"
    assert engine.train_specs[0].max_frames == 30
    assert engine.decided_car_pos == [200 - Car.CAR_SIZE_X / 2, 500 - Car.CAR_SIZE_Y / 2]


def test_invalid_track_id_raises(workdir):
    with pytest.raises(ValueError):
        Engine(NEAT_CONFIG, False, 1, headless=True, track_id=7)


def test_missing_track_image_raises(workdir):
    # Previously this silently trained on a blank all-wall track.
    with pytest.raises(TrackError, match="missing.bmp"):
        Engine(NEAT_CONFIG, False, 1, headless=True, track_id=0)


def test_generation_runs_exactly_max_frames(workdir, monkeypatch, capsys):
    """Regression: frame_count used to be incremented twice per frame (half-length episodes)."""
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    engine.memory.hall_of_fame = []
    calls = {"n": 0}
    original = CarAI.compute

    def counting(self, track):
        calls["n"] += 1
        return original(self, track)

    monkeypatch.setattr(CarAI, "compute", counting)
    pop, config = _population()
    _run_generation(engine, pop, config)
    capsys.readouterr()
    assert calls["n"] == engine.train_specs[0].max_frames == 30


def test_end_of_generation_stats_and_hall_of_fame(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    engine.memory.hall_of_fame = []
    pop, config = _population()
    _run_generation(engine, pop, config)
    capsys.readouterr()

    stats = engine.memory.prev_gen
    assert set(stats) == {"gen", "best_fitness", "top_fitness", "median_fitness", "survival_rate", "avg_speed"}
    # Regression: avg_speed was always 0 (driven distance was never synced from the physics arrays).
    assert stats["avg_speed"] > 0

    with open("data/hall_of_fame/open.pkl", "rb") as f:     # per-track file
        hof = pickle.load(f)
    assert 0 < len(hof) <= HALL_OF_FAME_SIZE
    fits = [fit for fit, _ in hof]
    assert fits == sorted(fits, reverse=True)
    # Stored genomes are copies, not the live population objects.
    live = {id(g) for g in pop.population.values()}
    assert all(id(g) not in live for _, g in engine.memory.hall_of_fame)


def test_target_survival_raises_success(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, target_survival=0.0001)
    engine.memory.hall_of_fame = []
    pop, config = _population()
    with pytest.raises(SuccessTermination):
        _run_generation(engine, pop, config)
    capsys.readouterr()


def test_stagnation_raises(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    engine.memory.hall_of_fame = []
    big = (1e12, -100)    # unbeatable records set long ago
    engine.memory.best_fitness = engine.memory.best_median = engine.memory.survival_rate = big
    pop, config = _population()
    with pytest.raises(StagnationTermination):
        _run_generation(engine, pop, config)
    capsys.readouterr()


def test_infinite_never_stagnates(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, infinite=True)
    engine.memory.hall_of_fame = []
    big = (1e12, -100)
    engine.memory.best_fitness = engine.memory.best_median = engine.memory.survival_rate = big
    pop, config = _population()
    _run_generation(engine, pop, config)
    capsys.readouterr()


def test_visual_generation_renders(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=False)
    engine.memory.hall_of_fame = []
    pop, config = _population()
    _run_generation(engine, pop, config)
    capsys.readouterr()
    assert engine.screen is not None
    assert engine.generation == 1


# ---------------------------------------------------------------------------
# Shutdown and persistence (regressions: a manual stop never saved the best brain,
# and an interrupted Hall-of-Fame write truncated the file, which was then
# silently treated as "no Hall of Fame" and overwritten).
# ---------------------------------------------------------------------------

def _engine_with_elite(n_elites=1):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, infinite=True)
    pop, _ = _population(max(2, n_elites))
    genomes = list(pop.population.values())[:n_elites]
    engine.memory.hall_of_fame = [(100.0 - i, g) for i, g in enumerate(genomes)]
    return engine, genomes[0]


def test_ctrl_c_during_training_saves_best_brain(workdir, monkeypatch, capsys):
    engine, elite = _engine_with_elite()

    def interrupted(self, fitness_function, n=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(neat.Population, "run", interrupted)
    try:
        engine.start_ai()
    except KeyboardInterrupt:
        pytest.fail("KeyboardInterrupt escaped start_ai() without saving the best brain")
    capsys.readouterr()
    with open(engine.memory.best_brain_path, "rb") as f:
        assert pickle.load(f).key == elite.key


def test_closing_the_window_saves_best_brain(workdir, monkeypatch, capsys):
    engine, elite = _engine_with_elite()

    def closed(self, fitness_function, n=None):
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        engine.handle_events()
        raise AssertionError("handle_events() should stop training on QUIT")

    monkeypatch.setattr(neat.Population, "run", closed)
    try:
        engine.start_ai()
    except SystemExit:
        pytest.fail("closing the window called sys.exit() without saving the best brain")
    capsys.readouterr()
    with open(engine.memory.best_brain_path, "rb") as f:
        assert pickle.load(f).key == elite.key


# ---------------------------------------------------------------------------
# Regression: one Hall of Fame was shared by every track. Elites (and their scores)
# from track A were injected into training on track B, and new track-B brains could
# not enter the list until they beat track-A scores, so the "best brain" saved on
# stop/stagnation was a track-A brain.
# ---------------------------------------------------------------------------

def _foreign_elites(n=16, fitness=1e9):
    pop, _ = _population(n)
    return [(fitness, g) for g in pop.population.values()]


def test_hall_of_fame_is_saved_and_loaded_per_track(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    assert engine.memory.hall_of_fame_path == os.path.join("data", "hall_of_fame", "open.pkl")
    pop, config = _population()
    _run_generation(engine, pop, config)
    assert os.path.exists("data/hall_of_fame/open.pkl")
    again = Engine(NEAT_CONFIG, False, 1, headless=True)
    capsys.readouterr()
    assert [f for f, _ in again.memory.hall_of_fame] == [f for f, _ in engine.memory.hall_of_fame]


def test_other_tracks_hall_of_fame_is_not_used(workdir, capsys):
    os.makedirs("data/hall_of_fame")
    for path in ("data/hall_of_fame/other.pkl", "data/hall_of_fame.pkl"):   # other track + legacy
        with open(path, "wb") as f:
            pickle.dump(_foreign_elites(), f)
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    out = capsys.readouterr().out
    assert engine.memory.hall_of_fame == []
    assert "data/hall_of_fame.pkl" in out          # tells the user about the legacy file

    pop, config = _population()
    _run_generation(engine, pop, config)
    capsys.readouterr()
    run_keys = {g.key for g in pop.population.values()}
    assert engine.memory.hall_of_fame and all(g.key in run_keys for _, g in engine.memory.hall_of_fame)


def test_pop_size_overrides_the_neat_config(workdir, monkeypatch, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, infinite=True, pop_size=6)
    seen = {}

    def run(self, fitness_function, n=None):
        seen["n"] = len(self.population)
        raise KeyboardInterrupt

    monkeypatch.setattr(neat.Population, "run", run)
    engine.start_ai()
    capsys.readouterr()
    assert seen["n"] == 6


def test_window_stays_responsive_when_every_car_crashes_at_once(tmp_path, capsys):
    """Regression: with every car crashing on the first frame, generations drew nothing and
    handled no window events, so the window froze and couldn't be closed."""
    pygame.init()
    surf = pygame.Surface((800, 400))
    surf.fill((255, 255, 255))
    pygame.draw.rect(surf, (0, 0, 0), (20, 150, 760, 100))
    pygame.image.save(surf, str(tmp_path / "t.bmp"))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"current_track": "t", "tracks": {"t": {
        "image": str(tmp_path / "t.bmp"), "start_pos": [760, 200], "start_angle": 0, "max_frames": 600}}}))
    engine = Engine(NEAT_CONFIG, False, 2, headless=False, track_config_path=str(cfg), data_dir=str(tmp_path / "d"))
    counts = {"events": 0, "drawn": 0}
    handle = engine.handle_events
    engine.handle_events = lambda: (counts.__setitem__("events", counts["events"] + 1), handle())[1]
    from src.render import displays
    draw = displays.WindowDisplay.draw
    banners = []

    def counting_draw(self, frame, lead, banner=None):
        counts["drawn"] += 1
        banners.append(banner)
        return draw(self, frame, lead, banner)

    displays.WindowDisplay.draw = counting_draw
    try:
        pop, config = _population(8)
        engine.population = pop
        pop.run(engine.run_simulation, 2)
    finally:
        displays.WindowDisplay.draw = draw
    capsys.readouterr()
    assert counts["drawn"] == 2 and counts["events"] >= 4           # every generation drawn and responsive
    assert all(b and "All 8 cars crashed" in b for b in banners)
