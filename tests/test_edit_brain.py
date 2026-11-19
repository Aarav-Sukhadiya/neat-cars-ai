"""Tests for tools/edit_brain.py."""

import importlib.util
import pickle

import neat
import pytest

NEAT_CONFIG = "config/neat_config.ini"


def _tool():
    spec = importlib.util.spec_from_file_location("edit_brain", "tools/edit_brain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def genome():
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG)
    config.pop_size = 2
    g = next(iter(neat.Population(config).population.values()))
    g.fitness = 123.0
    return g


def test_node_names_round_trip():
    eb = _tool()
    assert [eb.node_name(k) for k in (-1, -4, -7, 0, 2, 3, 557)] == \
        ["s-90", "s0", "s90", "left", "accelerate", "brake", "hidden557"]
    for k in (-1, -4, -7, 0, 3, 557):
        assert eb.node_key(eb.node_name(k)) == k


def test_edits_change_a_copy_only(genome):
    eb = _tool()
    (a, b), conn = next(iter(genome.connections.items()))
    original_weight = conn.weight
    edited = eb.apply_edits(genome, weights=[(str(a), str(b), "2.5")], disable=[(str(a), str(b))],
                            biases=[("accelerate", "0.75")])
    assert edited.connections[(a, b)].weight == 2.5 and not edited.connections[(a, b)].enabled
    assert edited.nodes[2].bias == 0.75 and edited.fitness is None
    assert genome.connections[(a, b)].weight == original_weight and genome.fitness == 123.0


def test_rejects_missing_connection_and_out_of_range(genome):
    eb = _tool()
    missing = next((a, b) for a in range(-7, 0) for b in range(4) if (a, b) not in genome.connections) \
        if len(genome.connections) < 28 else None
    if missing:
        with pytest.raises(SystemExit, match="No connection"):
            eb.apply_edits(genome, weights=[(str(missing[0]), str(missing[1]), "1")])
    (a, b) = next(iter(genome.connections))
    with pytest.raises(SystemExit, match="outside"):
        eb.apply_edits(genome, weights=[(str(a), str(b), "99")])


def test_set_writes_new_file_and_never_overwrites(genome, tmp_path):
    eb = _tool()
    src = tmp_path / "brain.pkl"
    src.write_bytes(pickle.dumps(genome))
    (a, b) = next(iter(genome.connections))
    with pytest.raises(SystemExit, match="new file"):
        eb.main(["set", str(src), "--out", str(src), "--weight", str(a), str(b), "1"])
    out = tmp_path / "edited" / "brain.pkl"
    eb.main(["set", str(src), "--out", str(out), "--weight", str(a), str(b), "1.5"])
    assert pickle.loads(out.read_bytes()).connections[(a, b)].weight == 1.5
    assert pickle.loads(src.read_bytes()).connections[(a, b)].weight == genome.connections[(a, b)].weight


def test_hall_of_fame_index(genome, tmp_path):
    eb = _tool()
    hof = tmp_path / "hof.pkl"
    hof.write_bytes(pickle.dumps([(5.0, genome), (4.0, genome)]))
    g, fit = eb.load_brain(str(hof), 1)
    assert fit == 4.0 and g.key == genome.key
    with pytest.raises(SystemExit, match="0-1"):
        eb.load_brain(str(hof), 2)
