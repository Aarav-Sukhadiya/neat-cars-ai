"""tools/tune_brain.py: the brain codec and a tiny tuning run."""

import importlib.util
import json
import pickle

import neat
import numpy as np
import pygame
import pytest


def _tool():
    spec = importlib.util.spec_from_file_location("tune_brain", "tools/tune_brain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_codec_round_trip():
    tb = _tool()
    config = neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                neat.DefaultStagnation, "config/neat_config.ini")
    theta = np.random.default_rng(1).normal(size=32)
    g = tb.BrainCodec(config).genome(theta, key=5)
    assert g.key == 5 and g.fitness is None and len(g.connections) == 28
    assert np.allclose(tb.BrainCodec.theta(g), theta)
    assert g.connections[(-4, 2)].weight == pytest.approx(theta[2 * 7 + 3] / 1000)   # s0 -> accelerate


def test_scores_prefer_survival_over_crashing_after_more_laps():
    tb = _tool()
    res = {"t": dict(laps=np.array([5.0, 15.0, 15.0]), alive=np.array([1.0, 0.0, 1.0]))}
    safe, crashed, fast = tb.score(res, "fast")
    assert fast > safe > crashed


def test_tiny_tuning_run(tmp_path, capsys):
    tb = _tool()
    pygame.init()
    surf = pygame.Surface((1200, 400))
    surf.fill((255, 255, 255))
    pygame.draw.rect(surf, (0, 0, 0), (40, 120, 1120, 160))
    pygame.image.save(surf, str(tmp_path / "t.bmp"))
    (tmp_path / "t.json").write_text(json.dumps([[x, 120, x, 279] for x in range(300, 1100, 150)]))
    cfg = tmp_path / "track_config.json"
    cfg.write_text(json.dumps({"current_track": "t", "tracks": {"t": {
        "image": str(tmp_path / "t.bmp"), "checkpoints": str(tmp_path / "t.json"),
        "start_pos": [100, 200], "start_angle": 0, "max_frames": 60}}}))
    out = tmp_path / "brain.pkl"
    tb.main(["--out", str(out), "--iterations", "2", "--pop", "8", "--config", str(cfg)])
    brain = pickle.loads(out.read_bytes())
    assert len(brain.connections) == 28
    history = json.loads((tmp_path / "brain_history.json").read_text())
    assert [h["iteration"] for h in history] == [0, 1] and history[1]["best"] >= history[0]["score"]
    with pytest.raises(SystemExit, match="must differ"):
        tb.main(["--out", str(out), "--start", str(out), "--config", str(cfg)])
