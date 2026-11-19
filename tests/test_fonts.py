"""Regression: fonts cached across pygame.quit() are freed by SDL_ttf, and rendering
with them later segfaults (it crashed the test suite: a test drew the stats panel
after an earlier test had called pygame.quit())."""

import pygame

from src.render import theme


def test_theme_fonts_are_recreated_after_pygame_quit():
    pygame.init()
    before = theme.font(16, bold=True)
    before.render("x", True, (255, 255, 255))
    pygame.quit()
    pygame.init()
    after = theme.font(16, bold=True)
    assert after is not before
    assert after.render("x", True, (255, 255, 255)).get_width() > 0
    assert theme.font(16) is not after                 # bold and regular are cached separately
