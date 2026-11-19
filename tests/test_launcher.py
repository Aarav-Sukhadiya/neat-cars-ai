"""The launcher: settings -> main.py command, track administration, widgets, and the window."""

import json
import os

import pygame
import pytest

from src.launcher.settings import TrainSettings, available_brains
from src.launcher.track_admin import TrackAdmin
from src.ui.widgets import UI, Button, Choice, Stepper, TextInput, Toggle


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def test_default_settings_are_plain_main_py():
    assert TrainSettings().argv(python="python") == ["python", "main.py"]
    assert TrainSettings().problems() == []


def test_settings_argv_covers_every_option():
    s = TrainSettings(train_ids=[4, 5], eval_ids=[9], headless=True, pop=512, generations=50,
                      target_survival=80, eval_every=3, normalize_inputs=True, random_start=True, seed=7)
    assert s.argv(python="py") == ["py", "main.py", "--tracks", "4,5", "--headless", "--pop", "512",
                                   "--generations", "50", "--target-survival", "80", "--eval-tracks", "9",
                                   "--eval-every", "3", "--normalize-inputs", "--random-start", "--seed", "7"]
    one = TrainSettings(train_ids=[2], infinite=True, generations=50)
    assert one.argv(python="py") == ["py", "main.py", "--track", "2", "--infinite"]    # infinite wins


def test_settings_problems_and_persistence(tmp_path):
    bad = TrainSettings(train_ids=[1], eval_ids=[1], pop=1, reference_brain=str(tmp_path / "nope.pkl"))
    problems = " | ".join(bad.problems())
    assert "both a training and a held-out" in problems and "2 cars" in problems and "not found" in problems
    path = str(tmp_path / "s.json")
    TrainSettings(train_ids=[3], seed=5).save(path)
    loaded = TrainSettings.load(path)
    assert loaded.train_ids == [3] and loaded.seed == 5
    data = json.loads(open(path).read())
    data["from_a_newer_version"] = 1
    open(path, "w").write(json.dumps(data))
    assert TrainSettings.load(path).seed == 5                     # unknown keys ignored
    assert TrainSettings.load(str(tmp_path / "missing.json")) == TrainSettings()
    s = TrainSettings(train_ids=[0, 5], eval_ids=[7])
    s.drop_missing_tracks(6)
    assert s.train_ids == [0, 5] and s.eval_ids == []


def test_available_brains(tmp_path):
    (tmp_path / "edited").mkdir()
    (tmp_path / "edited" / "b.pkl").write_bytes(b"")
    (tmp_path / "edited" / "a.pkl").write_bytes(b"")
    (tmp_path / "best_car_brain.pkl").write_bytes(b"")
    assert [os.path.basename(p) for p in available_brains(str(tmp_path))] == ["a.pkl", "b.pkl", "best_car_brain.pkl"]


# ---------------------------------------------------------------------------
# Track administration
# ---------------------------------------------------------------------------

@pytest.fixture
def tracks_dir(tmp_path, monkeypatch):
    """Three small tracks in a temp working directory, plus one unused image."""
    pygame.init()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "assets" / "tracks").mkdir(parents=True)
    (tmp_path / "data" / "tracks").mkdir(parents=True)
    (tmp_path / "config").mkdir()
    entries = {}
    for i, key in enumerate(["a", "b", "c"]):
        surf = pygame.Surface((400, 300))
        surf.fill((255, 255, 255))
        pygame.draw.rect(surf, (0, 0, 0), (20, 100, 360, 100))
        pygame.image.save(surf, f"assets/tracks/{key}.bmp")
        (tmp_path / "data" / "tracks" / f"{key}.json").write_text(json.dumps([[200, 100, 200, 199]]))
        entries[key] = {"name": key.upper(), "image": f"assets/tracks/{key}.bmp",
                        "checkpoints": f"data/tracks/{key}.json", "start_pos": [60, 150], "start_angle": 0}
    pygame.image.save(pygame.Surface((10, 10)), "assets/tracks/unused.png")
    (tmp_path / "config" / "track_config.json").write_text(json.dumps({"current_track": "a", "tracks": entries}))
    return tmp_path


def test_track_admin_info_thumbnails_and_validation(tracks_dir):
    admin = TrackAdmin()
    admin.wait()
    assert [t.key for t in admin.tracks] == ["a", "b", "c"] and admin.tracks[0].is_current
    t = admin.tracks[1]
    assert (t.id, t.name, t.size, t.n_checkpoints) == (1, "B", (400, 300), 1)
    assert admin.thumb("b").get_size() == (220, 220) and admin.thumb("b", preview=True) is not None
    assert admin.status("b").status in ("OK", "WARN")
    assert admin.unregistered_images() == [os.path.join("assets", "tracks", "unused.png")]


def test_track_admin_edits_and_removes(tracks_dir):
    admin = TrackAdmin()
    admin.update("b", name="  Bee  ", max_frames=1200)
    with pytest.raises(ValueError):
        admin.update("b", max_frames=10)
    admin.set_current("c")
    cfg = json.loads(open("config/track_config.json").read())
    assert cfg["tracks"]["b"]["name"] == "Bee" and cfg["tracks"]["b"]["max_frames"] == 1200
    assert cfg["current_track"] == "c"
    admin.remove("a", delete_files=True)
    assert [t.key for t in admin.tracks] == ["b", "c"] and admin.tracks[0].id == 0
    assert not os.path.exists("assets/tracks/a.bmp") and os.path.exists("assets/tracks/b.bmp")
    admin.wait()


def test_tool_commands():
    assert TrackAdmin.cmd_test_drive(3)[1:] == ["play.py", "--track", "3", "--crash"]
    assert TrackAdmin.cmd_generate("hard", 2, 9)[1:] == ["tools/generate_tracks.py", "--difficulty", "hard",
                                                         "--count", "2", "--seed", "9"]
    assert TrackAdmin.cmd_rebuild(1)[-1] == "1" and TrackAdmin.cmd_draw_new()[-1] == "tools/track_editor.py"


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------

def _click(pos, button=1):
    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=pos, button=button)


def test_widgets_respond_to_clicks_wheel_and_typing():
    pygame.init()
    ui, surf = UI(), pygame.Surface((600, 400))
    hits = []
    b = Button((0, 0, 100, 30), "Go", lambda: hits.append(1))
    assert b.handle(_click((10, 10)), ui) and hits == [1]
    b.enabled = False
    assert not b.handle(_click((10, 10)), ui)

    t = Toggle((0, 40, 200, 30), "On?", False, lambda v: hits.append(v))
    t.handle(_click((5, 50)), ui)
    assert t.value is True and hits[-1] is True

    s = Stepper((0, 80, 300, 56), "N", 10, 5, 0, 20, lambda v: hits.append(v))
    s.handle(_click(s.plus.center), ui)
    s.handle(_click(s.plus.center), ui)
    s.handle(_click(s.plus.center), ui)
    assert s.value == 20                                       # clamped at hi
    ui.mouse = s.rect.center
    s.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=-1, x=0), ui)
    assert s.value == 15
    s.handle(_click(s.field.box.center), ui)                   # click the number, type a new one
    for ch in "7x":
        s.handle(pygame.event.Event(pygame.TEXTINPUT, text=ch), ui)
    s.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN), ui)
    assert s.value == 7 and hits[-1] == 7

    ti = TextInput((0, 150, 300, 56), "Name", "abc", lambda v: hits.append(v))
    ti.handle(_click(ti.box.center), ui)
    ti.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_BACKSPACE), ui)
    ti.handle(pygame.event.Event(pygame.TEXTINPUT, text="Z"), ui)
    ti.handle(_click((590, 390)), ui)                         # clicking elsewhere commits
    assert ti.text == "abZ" and hits[-1] == "abZ" and ui.focus is None
    ti.handle(_click(ti.box.center), ui)
    ti.handle(pygame.event.Event(pygame.TEXTINPUT, text="!"), ui)
    ti.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE), ui)
    assert ti.text == "abZ"                                    # Escape reverts

    c = Choice((0, 220, 300, 56), "Pick", ["x", "y", "z"], 0, lambda i: hits.append(i))
    c.handle(_click((c.box.right - 5, c.box.centery)), ui)
    c.handle(_click((c.box.x + 5, c.box.centery)), ui)        # left arrow goes back
    c.handle(_click((c.box.x + 5, c.box.centery)), ui)
    assert c.index == 2
    for w in (b, t, s, ti, c):
        w.draw(surf, ui)


# ---------------------------------------------------------------------------
# The window, driven by scripted clicks (a fake runner records what would run)
# ---------------------------------------------------------------------------

class FakeRunner:
    def __init__(self):
        self.started, self.stopped, self.running = [], 0, False
        self.label, self.returncode = "", 0
        self.lines, self.screen = [], []

    def start(self, argv, label, cwd=None):
        self.started.append(argv)
        self.label, self.running = label, True

    def stop(self, timeout=15.0):
        self.stopped += 1
        self.running = False

    def output(self, n):
        return ["GEN 1", "alive 12"][:n]

    def elapsed(self):
        return 3.0


def test_launcher_window_end_to_end(tracks_dir):
    from src.launcher.app import LauncherApp
    runner = FakeRunner()
    app = LauncherApp(size=(1440, 900), settings_path=str(tracks_dir / "ls.json"), runner=runner)
    app.admin.wait()
    app.step()

    # Train tab: tick track "b" for training and "c" as held-out, then Start.
    rows = dict((t.key, r) for t, r in app._list_rows(app.train_list, 58, "train"))
    train_b, _ = app._pill_rects(rows["b"])
    _, eval_c = app._pill_rects(rows["c"])
    app.handle(_click(train_b.center))
    app.handle(_click(eval_c.center))
    assert app.settings.train_ids == [1] and app.settings.eval_ids == [2]
    app.handle(_click(app.w_mode.box.center))                  # -> headless
    app.handle(_click(app.b_start.rect.center))
    assert runner.started[-1][1:] == ["main.py", "--track", "1", "--headless", "--eval-tracks", "2"]
    assert json.loads(open(tracks_dir / "ls.json").read())["train_ids"] == [1]     # remembered
    app.step()                                                 # draws the running state and output
    app.handle(_click(app.b_stop.rect.center))
    assert runner.stopped == 1
    app.step()                                                 # job finished -> back to idle

    # Tracks tab: select "c", rename it, remove "a" (two clicks); the ticked ids follow.
    app.handle(_click(app._tab_rects()["tracks"].center))
    assert app.tab == "tracks"
    rows = dict((t.key, r) for t, r in app._list_rows(app.tracks_list, 72, "tracks"))
    app.handle(_click(rows["a"].center))
    assert app.selected == "a"
    app.handle(_click(app.b_remove.rect.center))
    assert len(app.admin.tracks) == 3                          # first click only asks
    app.handle(_click(app.b_remove.rect.center))
    assert [t.key for t in app.admin.tracks] == ["b", "c"]
    assert app.settings.train_ids == [0] and app.settings.eval_ids == [1]    # still "b" and "c"
    app.handle(_click(app.b_generate.rect.center))
    assert runner.started[-1][1] == "tools/generate_tracks.py"
    runner.running = False
    app.step()
    app.admin.wait()
    app.step()
