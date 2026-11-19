"""The training window's HUD: the network view and the theme helpers."""

import neat
import numpy as np
import pygame
import pytest

from src.render import theme
from src.render.brain_view import ACTION_NAMES, NetworkView, node_depths

NEAT_CONFIG = "config/neat_config.ini"


def _genome(hidden=True):
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, NEAT_CONFIG)
    config.pop_size = 2
    g = next(iter(neat.Population(config).population.values()))
    if hidden:                                   # split a connection: input -4 -> hidden -> output 2
        g.mutate_add_node(config.genome_config)
    return g, config


def test_node_depths_put_hidden_nodes_between_inputs_and_outputs():
    depth = node_depths([-1, -2], [0, 1], [(-1, 5), (5, 6), (6, 0), (-2, 1)])
    assert depth[-1] == depth[-2] == 0
    assert depth[5] == 1 and depth[6] == 2
    assert depth[0] == depth[1] == 3                 # outputs all in the last column


def test_network_view_matches_neat_python_and_draws():
    pygame.init()
    g, config = _genome()
    view = NetworkView()
    surf = pygame.Surface((420, 300))
    view.set_brain(g, config, pygame.Rect(10, 10, 400, 280))
    inputs = np.array([30, 200, 800, 1900, 50, 400, 10], dtype=np.float32)
    choice = view.update(inputs)
    expected = neat.nn.FeedForwardNetwork.create(g, config).activate(inputs.astype(float).tolist())
    assert choice == int(np.argmax(expected))
    assert [view.values[k] for k in config.genome_config.output_keys] == pytest.approx(expected)
    view.draw(surf, alive=True)
    view.draw(surf, alive=False)
    assert "connections" in view.stats() and len(ACTION_NAMES) == 4
    # Every drawn node is inside the panel.
    assert all(view.rect.collidepoint(x, y) for x, y in view.layout.values())


def test_network_view_scales_inputs():
    g, config = _genome(hidden=False)
    view = NetworkView()
    view.set_brain(g, config, pygame.Rect(0, 0, 400, 280))
    view.update(np.full(7, 1920.0), input_scale=1 / 1920)
    assert all(view.values[k] == 1.0 for k in config.genome_config.input_keys)


def test_theme_helpers_draw_without_errors():
    pygame.init()
    surf = pygame.Surface((300, 200))
    content = theme.panel(surf, (5, 5, 290, 190), "History")
    assert content.y > 5
    theme.bar(surf, (10, 10, 100, 6), 1.7, theme.GOOD)              # clamped
    theme.bar(surf, (10, 20, 100, 6), float("nan"), theme.GOOD)
    theme.signed_bar(surf, (10, 30, 100, 6), -0.4)
    theme.sparkline(surf, (10, 40, 200, 60), [], theme.ACCENT, "empty")
    theme.sparkline(surf, (10, 40, 200, 60), [5.0], theme.ACCENT)
    theme.sparkline(surf, (10, 40, 200, 60), [1, 3, 2, 8], theme.ACCENT, "Best")
    assert theme.fmt_num(1234) == "1,234" and theme.fmt_num(56789) == "56.8k" and theme.fmt_num(2.5e6) == "2.5M"
    assert theme.activation_color(1.0) == theme.POS and theme.activation_color(-1.0) == theme.NEG
