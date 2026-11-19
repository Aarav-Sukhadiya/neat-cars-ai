"""Cached pygame fonts that are dropped on ``pygame.quit()``.

SDL_ttf frees every font when pygame quits; a ``Font`` object kept past that point
(e.g. in a module-level cache, or created at import time) crashes the process the
next time it renders. Fonts from :func:`get_font` are re-created after a quit.
"""

import pygame

_cache = {}


def get_font(name, size: int, fallback: str = "monospace", bold: bool = False) -> pygame.font.Font:
    """``pygame.font.SysFont(name, size, bold)``, cached until the next ``pygame.quit()``."""
    key = (name, size, bold)
    font = _cache.get(key)
    if font is None:
        if not _cache:
            # First font of this pygame session: forget the cache when pygame quits.
            pygame.register_quit(_cache.clear)
        if not pygame.font.get_init():
            pygame.font.init()
        try:
            font = pygame.font.SysFont(name, size, bold=bold)
        except Exception:
            font = pygame.font.SysFont(fallback, size, bold=bold)
        _cache[key] = font
    return font
