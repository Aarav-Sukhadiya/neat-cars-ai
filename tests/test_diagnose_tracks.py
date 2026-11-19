"""tools/diagnose_tracks.py on a tiny synthetic track."""

import importlib.util
import json

import pygame


def _tool():
    spec = importlib.util.spec_from_file_location("diagnose_tracks", "tools/diagnose_tracks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_diagnose_writes_stats_and_death_maps(tmp_path, capsys):
    pygame.init()
    surf = pygame.Surface((1000, 400))
    surf.fill((255, 255, 255))
    pygame.draw.rect(surf, (0, 0, 0), (40, 140, 920, 120))          # a straight corridor
    pygame.image.save(surf, str(tmp_path / "t.bmp"))
    (tmp_path / "t.json").write_text(json.dumps([[x, 140, x, 259] for x in range(250, 950, 150)]))
    cfg = tmp_path / "track_config.json"
    cfg.write_text(json.dumps({"current_track": "t", "tracks": {"t": {
        "image": str(tmp_path / "t.bmp"), "checkpoints": str(tmp_path / "t.json"),
        "start_pos": [100, 200], "start_angle": 0, "max_frames": 60}}}))
    out = tmp_path / "out"

    _tool().main(["0", "--generations", "2", "--pop", "16", "--out", str(out), "--config", str(cfg)])

    stats = json.loads((out / "stats.json").read_text())["t"]
    assert stats["cars"] == 16 and [g["gen"] for g in stats["generations"]] == [1, 2]
    g = stats["generations"][0]
    assert g["wall"] + g["starve"] + round(g["survival"] * 16 / 100) == 16      # every car accounted for
    assert set(g) >= {"cps_median", "cps_best", "laps_best", "died_early", "top_stalls"}
    assert (out / "t.png").exists()
    printed = capsys.readouterr().out
    assert "survival first->last" in printed and "gen   2" in printed
