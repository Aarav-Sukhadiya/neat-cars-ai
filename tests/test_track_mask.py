import json
import os

import pygame

from src.render.engine import Engine

os.environ["SDL_VIDEODRIVER"] = "dummy"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEAT_CONFIG = os.path.join(ROOT, "config", "neat_config.ini")


def test_engine_loads_mask_separately(tmp_path):
    pygame.init()
    visual = pygame.Surface((100, 100)); visual.fill((255, 0, 0))   # red visual
    mask = pygame.Surface((100, 100)); mask.fill((0, 0, 0))         # black (road) mask
    pygame.image.save(visual, str(tmp_path / "visual.bmp"))
    pygame.image.save(mask, str(tmp_path / "mask.bmp"))
    config = tmp_path / "track_config.json"
    config.write_text(json.dumps({"current_track": "t", "tracks": {"t": {
        "image": str(tmp_path / "visual.bmp"), "mask": str(tmp_path / "mask.bmp"), "start_pos": [50, 50]}}}))

    engine = Engine(NEAT_CONFIG, False, 10, headless=True, track_id=0, track_config_path=str(config))

    assert engine.track.mask_surface is not engine.track.surface
    assert engine.track.surface.get_at((50, 50)) == (255, 0, 0, 255)
    assert engine.track.mask_surface.get_at((50, 50)) == (0, 0, 0, 255)
