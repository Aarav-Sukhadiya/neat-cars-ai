"""RunMemory on its own: a temp data directory, no Engine, no pygame, no track images."""

import csv
import os
import pickle

import neat
import pytest

from src.ai import run_memory
from src.ai.run_memory import (HALL_OF_FAME_SIZE, STAGNATION_GENERATIONS, RunMemory, StagnationTermination,
                               SuccessTermination)

NEAT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "neat_config.ini")


def _genomes(n, fitness=None):
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG)
    config.pop_size = n
    genomes = list(neat.Population(config).population.items())
    for i, (_, g) in enumerate(genomes):
        g.fitness = float(i) if fitness is None else fitness
    return genomes


def test_files_live_under_data_dir(tmp_path, capsys):
    m = RunMemory("a+b__norm", str(tmp_path))
    assert m.hall_of_fame_path == str(tmp_path / "hall_of_fame" / "a+b__norm.pkl")
    assert m.best_brain_path == str(tmp_path / "best_car_brain.pkl")
    assert m.validation_path == str(tmp_path / "validation" / "a+b__norm.csv")
    assert m.hall_of_fame == [] and "Starting fresh" in capsys.readouterr().out


def test_end_generation_records_and_hall_of_fame(tmp_path, capsys):
    m = RunMemory("t", str(tmp_path))
    genomes = _genomes(20)
    survived = [i % 2 == 0 for i in range(20)]
    m.end_generation(1, genomes, survived, best_avg_speed=300.0, peak_median=7.0)
    assert m.prev_gen == {"gen": 1, "best_fitness": 18.0, "top_fitness": 19.0, "median_fitness": 7.0,
                          "survival_rate": 50.0, "avg_speed": 300.0}
    assert m.history == [m.prev_gen]
    assert m.best_fitness == (18.0, 1) and m.survival_rate == (50.0, 1)
    assert [f for f, _ in m.hall_of_fame] == sorted(range(4, 20), reverse=True)[:HALL_OF_FAME_SIZE]
    assert all(g is not live for (_, g), (_, live) in zip(m.hall_of_fame, genomes))   # copies
    with open(m.hall_of_fame_path, "rb") as f:
        assert len(pickle.load(f)) == HALL_OF_FAME_SIZE
    again = RunMemory("t", str(tmp_path))
    capsys.readouterr()
    assert [f for f, _ in again.hall_of_fame] == [f for f, _ in m.hall_of_fame]


def test_records_need_surviving_the_timer(tmp_path, capsys):
    m = RunMemory("t", str(tmp_path))
    m.end_generation(1, _genomes(4), [False] * 4, 10.0, 3.0)
    capsys.readouterr()
    assert m.best_fitness == (0.0, 0) and m.survival_rate == (0.0, 0)
    assert m.best_median == (3.0, 1)        # the median record counts the whole pack


def test_hall_of_fame_keeps_older_entry_on_tie(tmp_path, capsys):
    m = RunMemory("t", str(tmp_path))
    (_, g_old), (_, g_new) = _genomes(2, fitness=5.0)
    g_new.connections = g_old.connections   # identical brain signature
    m.hall_of_fame = [(5.0, g_old)]
    m.update_hall_of_fame([(1, g_new)])
    capsys.readouterr()
    assert len(m.hall_of_fame) == 1 and m.hall_of_fame[0][1] is g_old


def test_target_survival_and_stagnation(tmp_path, capsys):
    with pytest.raises(SuccessTermination):
        RunMemory("t", str(tmp_path), target_survival=50).end_generation(1, _genomes(2), [True, False], 0, 0)
    stale = RunMemory("t2", str(tmp_path))
    stale.best_fitness = stale.best_median = stale.survival_rate = (1e12, 0)
    stale.end_generation(STAGNATION_GENERATIONS, _genomes(2), [False, False], 0, 0)       # not yet
    with pytest.raises(StagnationTermination):
        stale.end_generation(STAGNATION_GENERATIONS + 1, _genomes(2), [False, False], 0, 0)
    forever = RunMemory("t3", str(tmp_path), infinite=True)
    forever.best_fitness = forever.best_median = forever.survival_rate = (1e12, 0)
    forever.end_generation(10_000, _genomes(2), [False, False], 0, 0)
    capsys.readouterr()


def test_save_best_defaults_to_hall_of_fame_top(tmp_path, capsys):
    m = RunMemory("t", str(tmp_path))
    m.save_best()                                   # empty Hall of Fame: nothing to save
    assert not os.path.exists(m.best_brain_path)
    genomes = _genomes(3)
    m.update_hall_of_fame(genomes)
    m.save_best()
    capsys.readouterr()
    with open(m.best_brain_path, "rb") as f:
        assert pickle.load(f).key == genomes[2][1].key


def test_log_validation_appends_rows(tmp_path):
    m = RunMemory("t", str(tmp_path))
    res = {"c": dict(best_laps=1.5, median_laps=0.25, survival=12.5)}
    m.log_validation(1, res, 16)
    m.log_validation(5, res, 16)
    with open(m.validation_path) as f:
        rows = list(csv.reader(f))
    assert rows[0][2] == "best_laps_top16" and [r[0] for r in rows[1:]] == ["1", "5"]
    assert rows[1][1:] == ["c", "1.500", "0.250", "12.5"]


# Regression: an interrupted Hall-of-Fame write truncated the file, which was then
# silently treated as "no Hall of Fame" and overwritten.

def test_interrupted_hall_of_fame_write_keeps_previous_file(tmp_path, monkeypatch, capsys):
    m = RunMemory("t", str(tmp_path))
    m.update_hall_of_fame(_genomes(2))                 # a good file on disk
    with open(m.hall_of_fame_path, "rb") as f:
        good = f.read()

    def dies_mid_write(obj, f, *args, **kwargs):
        f.write(b"\x80\x05partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(run_memory.pickle, "dump", dies_mid_write)
    with pytest.raises(KeyboardInterrupt):
        m.update_hall_of_fame(_genomes(3))
    capsys.readouterr()
    with open(m.hall_of_fame_path, "rb") as f:
        assert f.read() == good
    assert not any(p.endswith(".tmp") for p in os.listdir(os.path.dirname(m.hall_of_fame_path)))


@pytest.mark.parametrize("garbage", [b"", b"not a pickle at all"])
def test_corrupt_hall_of_fame_is_backed_up_not_overwritten(tmp_path, capsys, garbage):
    path = tmp_path / "hall_of_fame" / "t.pkl"
    path.parent.mkdir()
    path.write_bytes(garbage)
    m = RunMemory("t", str(tmp_path))
    assert m.hall_of_fame == [] and "could not be read" in capsys.readouterr().out
    assert (tmp_path / "hall_of_fame" / "t.pkl.corrupt").read_bytes() == garbage
