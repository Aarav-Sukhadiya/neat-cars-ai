"""Regression: fonts cached across pygame.quit() are freed by SDL_ttf, and rendering
with them later segfaults (it crashed the test suite: a test drew the stats panel
after an earlier test had called pygame.quit())."""

import pygame

from src.render import stats_panel


def test_stats_panel_fonts_are_recreated_after_pygame_quit():
    pygame.init()
    before = stats_panel._label_font()
    before.render("x", True, (255, 255, 255))
    pygame.quit()
    pygame.init()
    after = stats_panel._label_font()
    assert after is not before
    assert after.render("x", True, (255, 255, 255)).get_width() > 0


def test_node_font_is_recreated_after_pygame_quit():
    from src.render.neural_network.node import Node
    pygame.init()
    before = Node.font()
    pygame.quit()
    pygame.init()
    after = Node.font()
    assert after is not before
    assert after.render("x", True, (0, 0, 0)).get_width() > 0
