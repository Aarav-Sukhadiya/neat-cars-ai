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
from src.render import engine as engine_mod
from src.render.engine import Engine, StagnationTermination, SuccessTermination
from src.tracks import TrackError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEAT_CONFIG = os.path.join(ROOT, "config", "neat_config.ini")


@pytest.fixture(autouse=True)
def restore_class_state():
    saved = (Car.DEFAULT_ANGLE, CarAI.MAX_FRAMES, CarAI.NN_POSITION)
    yield
    Car.DEFAULT_ANGLE, CarAI.MAX_FRAMES, CarAI.NN_POSITION = saved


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
    assert CarAI.MAX_FRAMES == 30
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
    engine.hall_of_fame = []
    calls = {"n": 0}
    original = CarAI.compute

    def counting(self, track):
        calls["n"] += 1
        return original(self, track)

    monkeypatch.setattr(CarAI, "compute", counting)
    pop, config = _population()
    _run_generation(engine, pop, config)
    capsys.readouterr()
    assert calls["n"] == CarAI.MAX_FRAMES


def test_end_of_generation_stats_and_hall_of_fame(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    engine.hall_of_fame = []
    pop, config = _population()
    _run_generation(engine, pop, config)
    capsys.readouterr()

    stats = engine.prev_gen_stats
    assert set(stats) == {"gen", "best_fitness", "median_fitness", "survival_rate", "avg_speed"}
    # Regression: avg_speed was always 0 (driven distance was never synced from the physics arrays).
    assert stats["avg_speed"] > 0

    with open("data/hall_of_fame/open.pkl", "rb") as f:     # per-track file
        hof = pickle.load(f)
    assert 0 < len(hof) <= engine_mod.HALL_OF_FAME_SIZE
    fits = [fit for fit, _ in hof]
    assert fits == sorted(fits, reverse=True)
    # Stored genomes are copies, not the live population objects.
    live = {id(g) for g in pop.population.values()}
    assert all(id(g) not in live for _, g in engine.hall_of_fame)


def test_hall_of_fame_keeps_older_entry_on_tie(workdir):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    pop, _ = _population(2)
    g_old, g_new = list(pop.population.values())
    g_new.connections = g_old.connections   # identical brain signature
    engine.hall_of_fame = [(5.0, g_old)]
    g_new.fitness = 5.0
    engine._update_hall_of_fame([(1, g_new)])
    assert len(engine.hall_of_fame) == 1 and engine.hall_of_fame[0][1] is g_old


def test_target_survival_raises_success(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, target_survival=0.0001)
    engine.hall_of_fame = []
    pop, config = _population()
    with pytest.raises(SuccessTermination):
        _run_generation(engine, pop, config)
    capsys.readouterr()


def test_stagnation_raises(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    engine.hall_of_fame = []
    big = (1e12, -100)    # unbeatable records set long ago
    engine.all_time_best_fitness = engine.all_time_best_median = engine.all_time_survival_rate = big
    pop, config = _population()
    with pytest.raises(StagnationTermination):
        _run_generation(engine, pop, config)
    capsys.readouterr()


def test_infinite_never_stagnates(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, infinite=True)
    engine.hall_of_fame = []
    big = (1e12, -100)
    engine.all_time_best_fitness = engine.all_time_best_median = engine.all_time_survival_rate = big
    pop, config = _population()
    _run_generation(engine, pop, config)
    capsys.readouterr()


def test_visual_generation_renders(workdir, capsys):
    engine = Engine(NEAT_CONFIG, False, 1, headless=False)
    engine.hall_of_fame = []
    pop, config = _population()
    _run_generation(engine, pop, config)
    capsys.readouterr()
    assert engine.screen is not None
    assert CarAI.NN_POSITION[0] == engine.WIDTH - engine.SIDEBAR_WIDTH + 30


# ---------------------------------------------------------------------------
# Shutdown and persistence (regressions: a manual stop never saved the best brain,
# and an interrupted Hall-of-Fame write truncated the file, which was then
# silently treated as "no Hall of Fame" and overwritten).
# ---------------------------------------------------------------------------

def _engine_with_elite(n_elites=1):
    engine = Engine(NEAT_CONFIG, False, 1, headless=True, infinite=True)
    pop, _ = _population(max(2, n_elites))
    genomes = list(pop.population.values())[:n_elites]
    engine.hall_of_fame = [(100.0 - i, g) for i, g in enumerate(genomes)]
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
    with open(engine_mod.BEST_BRAIN_PATH, "rb") as f:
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
    with open(engine_mod.BEST_BRAIN_PATH, "rb") as f:
        assert pickle.load(f).key == elite.key


def test_interrupted_hall_of_fame_write_keeps_previous_file(workdir, monkeypatch, capsys):
    engine, elite = _engine_with_elite()
    engine._update_hall_of_fame([])                    # a good file on disk
    with open(engine.hall_of_fame_path, "rb") as f:
        good = f.read()

    def dies_mid_write(obj, f, *args, **kwargs):
        f.write(b"\x80\x05partial")
        raise KeyboardInterrupt

    with monkeypatch.context() as m:     # scoped: keeps the fixture's chdir
        m.setattr(engine_mod.pickle, "dump", dies_mid_write)
        with pytest.raises(KeyboardInterrupt):
            engine._update_hall_of_fame([])
    capsys.readouterr()

    with open(engine.hall_of_fame_path, "rb") as f:
        assert f.read() == good
    assert not any(p.endswith(".tmp") for p in os.listdir(os.path.dirname(engine.hall_of_fame_path)))


@pytest.mark.parametrize("garbage", [b"", b"not a pickle at all"])
def test_corrupt_hall_of_fame_is_backed_up_not_overwritten(workdir, capsys, garbage):
    path = os.path.join(engine_mod.HALL_OF_FAME_DIR, "open.pkl")
    os.makedirs(engine_mod.HALL_OF_FAME_DIR)
    with open(path, "wb") as f:
        f.write(garbage)
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    out = capsys.readouterr().out
    assert engine.hall_of_fame == []
    assert "could not be read" in out
    with open(path + ".corrupt", "rb") as f:
        assert f.read() == garbage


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
    assert engine.hall_of_fame_path == os.path.join("data", "hall_of_fame", "open.pkl")
    pop, config = _population()
    _run_generation(engine, pop, config)
    assert os.path.exists("data/hall_of_fame/open.pkl")
    again = Engine(NEAT_CONFIG, False, 1, headless=True)
    capsys.readouterr()
    assert [f for f, _ in again.hall_of_fame] == [f for f, _ in engine.hall_of_fame]


def test_other_tracks_hall_of_fame_is_not_used(workdir, capsys):
    os.makedirs("data/hall_of_fame")
    for path in ("data/hall_of_fame/other.pkl", "data/hall_of_fame.pkl"):   # other track + legacy
        with open(path, "wb") as f:
            pickle.dump(_foreign_elites(), f)
    engine = Engine(NEAT_CONFIG, False, 1, headless=True)
    out = capsys.readouterr().out
    assert engine.hall_of_fame == []
    assert "data/hall_of_fame.pkl" in out          # tells the user about the legacy file

    pop, config = _population()
    _run_generation(engine, pop, config)
    capsys.readouterr()
    run_keys = {g.key for g in pop.population.values()}
    assert engine.hall_of_fame and all(g.key in run_keys for _, g in engine.hall_of_fame)
