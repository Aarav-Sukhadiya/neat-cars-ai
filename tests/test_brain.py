"""PopulationBrain: both inference backends agree, and the decision rules (scaling, ties)."""

import os
import random

import neat
import numpy as np
import pygame
import pytest

from src.ai.brain import PopulationBrain, available_backends
from src.ai.car_ai import CarAI
from src.render.track import Track
from src.tracks import wall_map

NEAT_CONFIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "neat_config.ini")
needs_torch = pytest.mark.skipif("torch" not in available_backends(), reason="PyTorch not installed")


def _evolved_genomes(n=64, generations=0, seed=3):
    """A population with varied topologies (mutated a few times so hidden nodes appear)."""
    random.seed(seed)
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG)
    config.pop_size = n
    genomes = list(neat.Population(config).population.items())
    for _ in range(25):
        for _, g in genomes:
            g.mutate(config.genome_config)
    return genomes, config


@needs_torch
def test_backends_choose_identical_actions():
    genomes, config = _evolved_genomes()
    rng = np.random.default_rng(0)
    inputs = rng.uniform(0, 1920, (len(genomes), 7)).astype(np.float32)
    rows = np.arange(0, len(genomes), 2)
    torch_brain = PopulationBrain(genomes, config, "torch")
    neat_brain = PopulationBrain(genomes, config, "neat")
    assert np.allclose(torch_brain._activate(inputs, rows), neat_brain._activate(inputs, rows), atol=1e-5)
    assert np.array_equal(torch_brain.choose(inputs, rows), neat_brain.choose(inputs, rows))
    scaled = [PopulationBrain(genomes, config, b, input_scale=1 / 1920) for b in ("torch", "neat")]
    assert np.array_equal(scaled[0].choose(inputs, rows), scaled[1].choose(inputs, rows))


def test_neat_backend_drives_a_whole_episode():
    """The CPU fallback is a full backend, not a hidden branch: CarAI runs on it."""
    pygame.init()
    genomes, config = _evolved_genomes(16)
    surf = pygame.Surface((1000, 1000))
    surf.fill((0, 0, 0))
    car_ai = CarAI(genomes, config, [400, 400], Track(1000, 1000), backend="neat", raycast_gpu=False)
    assert car_ai.brain.backend_name == "neat-python (CPU)" and not car_ai.raycast.use_gpu
    for _ in range(5):
        car_ai.compute(wall_map(surf))
    assert car_ai.remaining_cars > 0


def test_unknown_backend_is_rejected():
    genomes, config = _evolved_genomes(2)
    with pytest.raises(ValueError, match="Unknown inference backend"):
        PopulationBrain(genomes, config, "tpu")


def test_input_scale_reaches_the_networks():
    genomes, config = _evolved_genomes(4)
    seen = []
    brain = PopulationBrain(genomes, config, "neat", input_scale=0.5)
    brain._activate = lambda x, rows: seen.append(x) or np.zeros((len(rows), 4), dtype=np.float32)
    brain.choose(np.full((4, 7), 100.0, dtype=np.float32), np.arange(4))
    assert np.all(seen[0] == 50.0)


def test_ties_always_pick_left_by_default():
    outputs = np.ones((1000, 4), dtype=np.float32)
    assert (PopulationBrain.choose_actions(outputs) == 0).all()


def test_ties_are_broken_at_random_with_tie_rng():
    outputs = np.ones((4000, 4), dtype=np.float32)
    outputs[:, 3] = -1.0                                   # 3 tied, one clearly lower
    choices = PopulationBrain.choose_actions(outputs, np.random.default_rng(0))
    counts = np.bincount(choices, minlength=4)
    assert counts[3] == 0
    assert all(1100 < c < 1550 for c in counts[:3])       # ~1/3 each
    clear = np.array([[0.1, 0.9, 0.2, 0.3]], dtype=np.float32)
    assert PopulationBrain.choose_actions(clear, np.random.default_rng(0))[0] == 1
