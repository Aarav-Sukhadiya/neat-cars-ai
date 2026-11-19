"""The launcher window: pick tracks and settings, start / stop training, manage tracks.

Two tabs:

* **Train**: tick training tracks and held-out tracks, set the options, see the exact
  ``main.py`` command, Start / Stop. Training runs as its own process (its own window,
  or headless with its dashboard shown here).
* **Tracks**: every track with its thumbnail and validator status; for the selected one:
  rename, episode length, set as default, test-drive, rebuild or edit checkpoints,
  diagnose, remove. Add tracks by drawing, importing an image, or generating them.

Tools (track editor, importers, generator, ...) also run as their own process; the
track list reloads when they finish. One process at a time.
"""

import os
import re
import time
from typing import List, Optional

import neat
import pygame

from src.launcher.runner import Runner
from src.launcher.settings import SETTINGS_PATH, TrainSettings, available_brains
from src.launcher.track_admin import TrackAdmin, TrackInfo
from src.render import theme
from src.tracks import TRACK_CONFIG_PATH
from src.ui.widgets import UI, Button, Choice, Stepper, TextInput, Toggle

NEAT_CONFIG_PATH = "config/neat_config.ini"
HEADER = 64
MARGIN = 16
STATUS_COLORS = {"OK": theme.GOOD, "WARN": theme.WARN, "FAIL": theme.BAD}


def _default_pop() -> int:
    try:
        return neat.config.Config(neat.DefaultGenome, neat.DefaultReproduction, neat.DefaultSpeciesSet,
                                  neat.DefaultStagnation, NEAT_CONFIG_PATH).pop_size
    except Exception:
        return 1024


class LauncherApp:
    def __init__(self, size=None, config_path: str = TRACK_CONFIG_PATH, settings_path: str = SETTINGS_PATH,
                 runner: Optional[Runner] = None):
        pygame.init()
        pygame.key.start_text_input()
        if size is None:
            try:
                dw, dh = pygame.display.get_desktop_sizes()[0]
            except (AttributeError, IndexError, pygame.error):
                dw, dh = 1440, 900
            size = (max(1180, min(1500, int(dw * 0.92))), max(820, min(940, int(dh * 0.9))))
        self.W, self.H = size
        self.console_h = 190 if self.H >= 880 else 150
        self.screen = pygame.display.set_mode(size)
        pygame.display.set_caption("NEAT Cars - Launcher")
        self.clock = pygame.time.Clock()
        self.ui = UI()
        self.config_path, self.settings_path = config_path, settings_path
        self.admin = TrackAdmin(config_path)
        self.settings = TrainSettings.load(settings_path)
        self.settings.drop_missing_tracks(len(self.admin.tracks))
        self.default_pop = _default_pop()
        self.runner = runner or Runner()
        self.tab = "train"
        self.scroll = {"train": 0, "tracks": 0}
        self.selected: Optional[str] = self.admin.tracks[0].key if self.admin.tracks else None
        self.confirm_remove_until = 0.0
        self.job_kind: Optional[str] = None           # "train" or "tool" while the runner runs
        self.message = ("", theme.MUTED, 0.0)
        self.running = True
        self._build()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _areas(self):
        body = pygame.Rect(MARGIN, HEADER + 8, self.W - 2 * MARGIN, self.H - HEADER - 8 - self.console_h - 2 * MARGIN)
        console = pygame.Rect(MARGIN, body.bottom + MARGIN, self.W - 2 * MARGIN, self.console_h)
        return body, console

    def _build(self) -> None:
        body, console = self._areas()
        s = self.settings
        # --- Train tab ---
        self.train_list = pygame.Rect(body.x, body.y, int(body.w * 0.5) - 8, body.h)
        sp = pygame.Rect(self.train_list.right + 16, body.y, body.right - self.train_list.right - 16, body.h)
        self.settings_panel = sp
        cw = (sp.w - 3 * 20) // 2
        c1, c2 = sp.x + 20, sp.x + 40 + cw
        y = sp.y + 44
        self.w_mode = Choice((c1, y, cw, 56), "Mode", ["Window: watch training", "Headless: faster, stats here"],
                             1 if s.headless else 0, lambda i: setattr(self.settings, "headless", i == 1))
        self.w_pop = Stepper((c2, y, cw, 56), "Cars per generation", s.pop or self.default_pop, 256, 2, 65536,
                             lambda v: setattr(self.settings, "pop", None if v == self.default_pop else int(v)),
                             hint=f"config: {self.default_pop:,}")
        y += 76
        self.w_gens = Stepper((c1, y, cw, 56), "Generations", s.generations, 50, 1, 1_000_000,
                              lambda v: setattr(self.settings, "generations", int(v)))
        self.w_infinite = Toggle((c2, y + 18, cw, 38), "Run forever", s.infinite, self._set_infinite,
                                 "no limit, no stagnation stop")
        y += 76
        self.w_target = Stepper((c1, y, cw, 56), "Stop at survival %", s.target_survival, 5, 0, 100,
                                lambda v: setattr(self.settings, "target_survival", float(v)), integer=False,
                                hint="0 = off")
        self.w_eval_every = Stepper((c2, y, cw, 56), "Held-out every N gens", s.eval_every, 1, 1, 1000,
                                    lambda v: setattr(self.settings, "eval_every", int(v)))
        y += 76
        self.w_norm = Toggle((c1, y, cw, 40), "Normalise inputs", s.normalize_inputs,
                             lambda v: setattr(self.settings, "normalize_inputs", v), "distance / 1920, own Hall of Fame")
        self.w_random = Toggle((c2, y, cw, 40), "Random starts", s.random_start,
                               lambda v: setattr(self.settings, "random_start", v), "behind a random checkpoint")
        y += 58
        self.w_seed = TextInput((c1, y, cw, 56), "Seed", "" if s.seed is None else str(s.seed), self._set_seed,
                                placeholder="random", allowed="0123456789")
        self.brains = available_brains()
        self.w_ref = Choice((c2, y, cw, 56), "Reference car (gold REF)", ["None"] + [os.path.basename(b) for b in self.brains],
                            (self.brains.index(s.reference_brain) + 1) if s.reference_brain in self.brains else 0,
                            self._set_reference)
        y += 76
        self.w_reset = Button((c1, y, cw, 36), "Reset to defaults", self._reset_settings)
        self.train_widgets = [self.w_mode, self.w_pop, self.w_gens, self.w_infinite, self.w_target, self.w_eval_every,
                              self.w_norm, self.w_random, self.w_seed, self.w_ref, self.w_reset]
        self.w_infinite.on_change(s.infinite)

        # --- Tracks tab ---
        self.tracks_list = pygame.Rect(body.x, body.y, int(body.w * 0.3), body.h)
        dx = self.tracks_list.right + 16
        self.details_panel = pygame.Rect(dx, body.y, int(body.w * 0.4), body.h)
        ax = self.details_panel.right + 16
        self.add_panel = pygame.Rect(ax, body.y, body.right - ax, body.h)
        d = self.details_panel
        fx = d.x + 20 + 220 + 20
        fw = d.right - 20 - fx
        self.w_name = TextInput((fx, d.y + 44, fw, 54), "Name", "", self._rename)
        self.w_frames = Stepper((fx, d.y + 112, fw, 54), "Episode length (frames)", 3600, 600, 60, 720_000,
                                self._set_frames, hint="60 frames = 1 s")
        by = d.y + 44 + 220 + 128
        bw = (d.w - 40 - 2 * 10) // 3
        row = lambda i, j: (d.x + 20 + j * (bw + 10), by + i * 46, bw, 36)  # noqa: E731
        self.b_default = Button(row(0, 0), "Set as default", self._set_default)
        self.b_drive = Button(row(0, 1), "Test drive", self._test_drive)
        self.b_diagnose = Button(row(0, 2), "Diagnose", self._diagnose)
        self.b_rebuild = Button(row(1, 0), "Rebuild checkpoints", self._rebuild)
        self.b_edit_cps = Button(row(1, 1), "Edit checkpoints", self._edit_checkpoints)
        self.b_remove = Button(row(1, 2), "Remove track", self._remove, kind="danger")
        self.w_delete_files = Toggle((d.x + 20, by + 2 * 46, d.w - 40, 34), "Also delete its files", False,
                                     hint="image and checkpoints, unless another track uses them")
        a = self.add_panel
        aw = a.w - 40
        self.b_draw = Button((a.x + 20, a.y + 58, aw, 36), "Draw a new track (editor)", self._draw_new, kind="primary")
        self.unregistered = self.admin.unregistered_images()
        self.w_image = Choice((a.x + 20, a.y + 128, aw, 54), "Image in assets/tracks",
                              [os.path.basename(p) for p in self.unregistered] or ["(none unused)"])
        self.w_image_path = TextInput((a.x + 20, a.y + 188, aw, 54), "or a path", "", placeholder="path/to/track.png")
        self.b_auto = Button((a.x + 20, a.y + 250, aw, 34), "Auto-import (click along the road)", self._auto_import)
        self.b_manual = Button((a.x + 20, a.y + 290, aw, 34), "Place checkpoints by hand", self._manual_import)
        half = (aw - 12) // 2
        self.w_difficulty = Choice((a.x + 20, a.y + 362, aw, 54), "Difficulty", ["easy", "medium", "hard", "mixed"], 3)
        self.w_count = Stepper((a.x + 20, a.y + 422, half, 54), "How many", 2, 1, 1, 20)
        self.w_gen_seed = Stepper((a.x + 32 + half, a.y + 422, half, 54), "First seed", self._next_seed(), 1, 1, 100_000)
        self.b_generate = Button((a.x + 20, a.y + 486, aw, 36), "Generate tracks", self._generate, kind="primary")
        self.track_widgets = [self.w_name, self.w_frames, self.b_default, self.b_drive, self.b_diagnose, self.b_rebuild,
                              self.b_edit_cps, self.b_remove, self.w_delete_files, self.b_draw, self.w_image,
                              self.w_image_path, self.b_auto, self.b_manual, self.w_difficulty, self.w_count,
                              self.w_gen_seed, self.b_generate]

        # --- Bottom bar ---
        self.b_start = Button((console.right - 190, console.y + 10, 170, 40), "Start training", self._start, kind="good")
        self.b_stop = Button((console.right - 190, console.y + 10, 170, 40), "Stop", self._stop, kind="danger")
        self.b_clear = Button((console.right - 290, console.y + 10, 90, 40), "Clear", self._clear_output)
        self._select(self.selected)

    # ------------------------------------------------------------------
    # Settings callbacks
    # ------------------------------------------------------------------

    def _set_infinite(self, v: bool) -> None:
        self.settings.infinite = v
        self.w_gens.enabled = not v

    def _set_seed(self, text: str) -> None:
        self.settings.seed = int(text) if text.strip() else None

    def _set_reference(self, i: int) -> None:
        self.settings.reference_brain = self.brains[i - 1] if i > 0 else None

    def _reset_settings(self) -> None:
        keep_tracks = (self.settings.train_ids, self.settings.eval_ids)
        self.settings = TrainSettings(*keep_tracks)
        self._build()
        self.flash("Settings reset to the defaults.")

    # ------------------------------------------------------------------
    # Tracks
    # ------------------------------------------------------------------

    def _track(self, key) -> Optional[TrackInfo]:
        return next((t for t in self.admin.tracks if t.key == key), None)

    def _select(self, key) -> None:
        t = self._track(key) or (self.admin.tracks[0] if self.admin.tracks else None)
        self.selected = t.key if t else None
        self.confirm_remove_until = 0.0
        if t:
            self.w_name.set(t.name)
            self.w_frames.set(t.max_frames)

    def _next_seed(self) -> int:
        seeds = [int(m.group(1)) for t in self.admin.tracks for m in [re.match(r"gen_\w+?_(\d+)$", t.key)] if m]
        return max(seeds, default=0) + 1

    def _rename(self, text: str) -> None:
        if self.selected and text.strip():
            self.admin.update(self.selected, name=text)
            self.flash(f"Renamed to '{text.strip()}'.")

    def _set_frames(self, v) -> None:
        if self.selected:
            self.admin.update(self.selected, max_frames=int(v))
            self.flash(f"Episode length set to {int(v):,} frames ({int(v) / 60:.0f} s).")

    def _set_default(self) -> None:
        if self.selected:
            self.admin.set_current(self.selected)
            self.flash(f"'{self._track(self.selected).name}' is now the default track.")

    def _remove(self) -> None:
        t = self._track(self.selected)
        if not t:
            return
        if time.time() > self.confirm_remove_until:
            self.confirm_remove_until = time.time() + 4
            self.flash(f"Click 'Remove track' again within 4 s to remove '{t.name}'.", theme.WARN)
            return
        self.admin.remove(t.key, delete_files=self.w_delete_files.value)
        # Later tracks' ids shift down by one: keep the ticked tracks pointing at the same tracks.
        shift = lambda ids: [i - (i > t.id) for i in ids if i != t.id]  # noqa: E731
        self.settings.train_ids, self.settings.eval_ids = shift(self.settings.train_ids), shift(self.settings.eval_ids)
        self.flash(f"Removed '{t.name}'" + (" and its files." if self.w_delete_files.value else "."), theme.WARN)
        self._after_tracks_changed()

    def _after_tracks_changed(self) -> None:
        self.settings.drop_missing_tracks(len(self.admin.tracks))
        self.unregistered = self.admin.unregistered_images()
        self.w_image.set_options([os.path.basename(p) for p in self.unregistered] or ["(none unused)"])
        self.w_gen_seed.set(self._next_seed())
        self._select(self.selected)

    def _image_choice(self) -> Optional[str]:
        path = self.w_image_path.text.strip()
        if path:
            return path if os.path.exists(path) else None
        return self.unregistered[self.w_image.index] if self.unregistered else None

    # ------------------------------------------------------------------
    # Jobs (one process at a time)
    # ------------------------------------------------------------------

    def _run(self, argv: List[str], label: str, kind: str = "tool") -> None:
        if self.runner.running:
            self.flash(f"'{self.runner.label}' is still running.", theme.WARN)
            return
        self.runner.start(argv, label)
        self.job_kind = kind
        self.flash(f"Started: {label}")

    def _start(self) -> None:
        problems = self.settings.problems()
        if problems:
            self.flash("Can't start: " + "; ".join(problems), theme.BAD)
            return
        self.settings.save(self.settings_path)
        self._run(self.settings.argv(), "Training", "train")

    def _stop(self) -> None:
        self.runner.stop()
        self.flash("Stopping (training saves its best brain first)...", theme.WARN)

    def _clear_output(self) -> None:
        if not self.runner.running:
            self.runner.lines.clear()
            self.runner.screen = []

    def _test_drive(self):
        t = self._track(self.selected)
        if t:
            self._run(TrackAdmin.cmd_test_drive(t.id), f"Test drive: {t.name}")

    def _diagnose(self):
        t = self._track(self.selected)
        if t:
            self._run(TrackAdmin.cmd_diagnose(t.id), f"Diagnose: {t.name}")

    def _rebuild(self):
        t = self._track(self.selected)
        if t:
            self._run(TrackAdmin.cmd_rebuild(t.id), f"Rebuild checkpoints: {t.name}")

    def _edit_checkpoints(self):
        t = self._track(self.selected)
        if t:
            self._run(TrackAdmin.cmd_edit_checkpoints(t.image), f"Edit checkpoints: {t.name}")

    def _draw_new(self):
        self._run(TrackAdmin.cmd_draw_new(), "Track editor")

    def _auto_import(self):
        img = self._image_choice()
        if not img:
            self.flash("Pick an image (or type a path that exists).", theme.BAD)
            return
        self._run(TrackAdmin.cmd_auto_import(img), f"Auto-import: {os.path.basename(img)}")

    def _manual_import(self):
        img = self._image_choice()
        if not img:
            self.flash("Pick an image (or type a path that exists).", theme.BAD)
            return
        self._run(TrackAdmin.cmd_edit_checkpoints(img), f"Place checkpoints: {os.path.basename(img)}")

    def _generate(self):
        diff = self.w_difficulty.options[self.w_difficulty.index]
        self._run(TrackAdmin.cmd_generate(diff, int(self.w_count.value), int(self.w_gen_seed.value)),
                  f"Generate {int(self.w_count.value)} {diff} tracks")

    def _poll_job(self) -> None:
        if self.job_kind and not self.runner.running:
            code = self.runner.returncode
            kind, self.job_kind = self.job_kind, None
            ok = code in (0, None, -2, 130)            # Ctrl+C on purpose also counts as a clean stop
            self.flash(f"{self.runner.label} finished" + ("." if ok else f" with exit code {code}."),
                       theme.GOOD if ok else theme.BAD)
            if kind == "tool":                          # a tool may have changed the tracks
                self.admin.reload()
                self._after_tracks_changed()
            self.brains = available_brains()
            self.w_ref.set_options(["None"] + [os.path.basename(b) for b in self.brains], self.w_ref.index)

    def flash(self, text: str, color=theme.ACCENT) -> None:
        self.message = (text, color, time.time())

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def _list_rows(self, rect: pygame.Rect, row_h: int, tab: str):
        """``(TrackInfo, row rect)`` for the visible rows of a scrolled list."""
        top = rect.y + 44 - self.scroll[tab]
        out = []
        for i, t in enumerate(self.admin.tracks):
            r = pygame.Rect(rect.x + 10, top + i * (row_h + 6), rect.w - 20, row_h)
            if r.bottom > rect.y + 40 and r.y < rect.bottom - 6:
                out.append((t, r))
        return out

    def handle(self, event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
            return
        if event.type == pygame.MOUSEMOTION:
            self.ui.mouse = event.pos
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for name, rect in self._tab_rects().items():
                if rect.collidepoint(event.pos):
                    self.ui.set_focus(None)
                    self.tab = name
                    return
        busy = self.runner.running
        self.b_start.visible, self.b_stop.visible = not busy, busy
        for w in [self.b_start, self.b_stop, self.b_clear]:
            if w.handle(event, self.ui):
                return
        widgets = self.train_widgets if self.tab == "train" else self.track_widgets
        for w in widgets:
            if w.handle(event, self.ui):
                return
        if self.tab == "train":
            self._handle_train_list(event)
        else:
            self._handle_tracks_list(event)

    def _scroll(self, event, rect, tab, row_h) -> bool:
        if event.type == pygame.MOUSEWHEEL and rect.collidepoint(self.ui.mouse):
            content = len(self.admin.tracks) * (row_h + 6)
            self.scroll[tab] = max(0, min(max(0, content - (rect.h - 54)), self.scroll[tab] - event.y * 40))
            return True
        return False

    def _handle_train_list(self, event) -> None:
        if self._scroll(event, self.train_list, "train", 58):
            return
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return
        for t, r in self._list_rows(self.train_list, 58, "train"):
            train_box, eval_box = self._pill_rects(r)
            s = self.settings
            if train_box.collidepoint(event.pos):
                s.train_ids = sorted(set(s.train_ids) ^ {t.id})
                s.eval_ids = [i for i in s.eval_ids if i != t.id]
            elif eval_box.collidepoint(event.pos):
                s.eval_ids = sorted(set(s.eval_ids) ^ {t.id})
                s.train_ids = [i for i in s.train_ids if i != t.id]

    def _handle_tracks_list(self, event) -> None:
        if self._scroll(event, self.tracks_list, "tracks", 72):
            return
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for t, r in self._list_rows(self.tracks_list, 72, "tracks"):
                if r.collidepoint(event.pos):
                    self._select(t.key)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _tab_rects(self):
        return {"train": pygame.Rect(260, 14, 120, 36), "tracks": pygame.Rect(390, 14, 120, 36)}

    @staticmethod
    def _pill_rects(row: pygame.Rect):
        return (pygame.Rect(row.right - 196, row.centery - 15, 88, 30),
                pygame.Rect(row.right - 100, row.centery - 15, 92, 30))

    def draw(self) -> None:
        s = self.screen
        s.fill(theme.BG)
        self._draw_header()
        if self.tab == "train":
            self._draw_train()
        else:
            self._draw_tracks()
        self._draw_console()
        pygame.display.flip()

    def _draw_header(self) -> None:
        s = self.screen
        pygame.draw.rect(s, theme.PANEL, (0, 0, self.W, HEADER))
        pygame.draw.line(s, theme.EDGE, (0, HEADER), (self.W, HEADER))
        theme.text(s, "NEAT Cars", (MARGIN + 4, 14), 24, theme.TEXT, bold=True)
        theme.text(s, "launcher", (MARGIN + 6, 42), 12, theme.MUTED)
        for name, rect in self._tab_rects().items():
            active = self.tab == name
            pygame.draw.rect(s, theme.PANEL_HI if active else theme.PANEL, rect, border_radius=8)
            if active:
                pygame.draw.rect(s, theme.ACCENT, (rect.x + 14, rect.bottom - 3, rect.w - 28, 3), border_radius=2)
            theme.text(s, name.title(), rect.center, 15, theme.TEXT if active else theme.MUTED, "center", bold=active)
        # Status chip (right).
        if self.runner.running:
            label = f"{self.runner.label} running · {int(self.runner.elapsed()) // 60}:{int(self.runner.elapsed()) % 60:02d}"
            color = theme.GOOD
        else:
            label, color = "idle", theme.MUTED
        r = theme.text(s, label, (self.W - MARGIN - 4, HEADER // 2), 14, color, "midright", bold=True)
        pygame.draw.circle(s, color, (r.x - 10, r.centery), 5)
        msg, mcolor, t0 = self.message
        if msg and time.time() - t0 < 8:
            theme.text(s, msg, (540, HEADER // 2), 14, mcolor, "midleft")

    def _thumb(self, key, size, preview=False):
        img = self.admin.thumb(key, preview)
        return pygame.transform.smoothscale(img, (size, size)) if img is not None else None

    def _status_chip(self, key, pos, anchor="midright") -> None:
        v = self.admin.status(key)
        label, color = (v.status, STATUS_COLORS[v.status]) if v else ("checking...", theme.FAINT)
        theme.text(self.screen, label, pos, 12, color, anchor, bold=True)

    def _draw_train(self) -> None:
        s, st = self.screen, self.settings
        content = theme.panel(s, self.train_list, "Tracks: tick what to train on")
        clip = s.get_clip()
        s.set_clip(self.train_list.inflate(-4, -44).move(0, 18))
        for t, r in self._list_rows(self.train_list, 58, "train"):
            pygame.draw.rect(s, theme.PANEL_HI, r, border_radius=8)
            thumb = self._thumb(t.key, 46)
            if thumb:
                s.blit(thumb, (r.x + 6, r.y + 6))
            else:
                pygame.draw.rect(s, theme.PANEL, (r.x + 6, r.y + 6, 46, 46), border_radius=4)
            theme.text(s, f"{t.id}  {t.name}", (r.x + 62, r.y + 9), 15, theme.TEXT, bold=True)
            info = f"{t.n_checkpoints if t.n_checkpoints is not None else '?'} checkpoints · {t.max_frames / 60:.0f} s"
            if t.is_current:
                info += " · default"
            theme.text(s, info, (r.x + 62, r.y + 31), 12, theme.MUTED)
            self._status_chip(t.key, (r.right - 206, r.centery))
            train_box, eval_box = self._pill_rects(r)
            for box, label, on, color in ((train_box, "Train", t.id in st.train_ids, theme.ACCENT),
                                          (eval_box, "Held-out", t.id in st.eval_ids, theme.WARN)):
                pygame.draw.rect(s, color if on else theme.PANEL, box, border_radius=15)
                pygame.draw.rect(s, color if on else theme.EDGE, box, width=1, border_radius=15)
                lr = theme.text(s, label, (box.centerx + (6 if on else 0), box.centery), 13,
                                (12, 16, 24) if on else theme.MUTED, "center", bold=on)
                if on:                                  # a drawn check mark
                    cx, cy = lr.x - 10, box.centery
                    pygame.draw.lines(s, (12, 16, 24), False, [(cx - 5, cy), (cx - 1, cy + 4), (cx + 6, cy - 4)], 2)
        s.set_clip(clip)
        if not st.train_ids:
            cur = next((t.name for t in self.admin.tracks if t.is_current), "?")
            theme.text(s, f"Nothing ticked: trains on the default track ({cur}).", (content.x, self.train_list.bottom - 22),
                       12, theme.MUTED)

        theme.panel(s, self.settings_panel, "Settings")
        for w in self.train_widgets:
            w.draw(s, self.ui)
        problems = st.problems()
        if problems:
            theme.text(s, "Can't start: " + problems[0], (self.settings_panel.x + 20, self.settings_panel.bottom - 28), 13, theme.BAD)

    def _draw_tracks(self) -> None:
        s = self.screen
        theme.panel(s, self.tracks_list, f"Tracks ({len(self.admin.tracks)})")
        clip = s.get_clip()
        s.set_clip(self.tracks_list.inflate(-4, -44).move(0, 18))
        for t, r in self._list_rows(self.tracks_list, 72, "tracks"):
            sel = t.key == self.selected
            pygame.draw.rect(s, theme.PANEL_HI if sel else theme.PANEL, r, border_radius=8)
            pygame.draw.rect(s, theme.ACCENT if sel else theme.EDGE, r, width=2 if sel else 1, border_radius=8)
            thumb = self._thumb(t.key, 58)
            if thumb:
                s.blit(thumb, (r.x + 7, r.y + 7))
            theme.text(s, f"{t.id}  {t.name}", (r.x + 74, r.y + 12), 14, theme.TEXT, bold=True)
            theme.text(s, t.key + ("  · default" if t.is_current else ""), (r.x + 74, r.y + 34), 12, theme.MUTED)
            self._status_chip(t.key, (r.x + 74, r.y + 52), "topleft")
        s.set_clip(clip)

        d = theme.panel(s, self.details_panel, "Selected track")
        t = self._track(self.selected)
        if t:
            preview = self._thumb(t.key, 220, preview=True)
            pr = pygame.Rect(self.details_panel.x + 20, self.details_panel.y + 44, 220, 220)
            if preview:
                s.blit(preview, pr)
            else:
                pygame.draw.rect(s, theme.PANEL_HI, pr, border_radius=6)
                theme.text(s, "loading...", pr.center, 13, theme.FAINT, "center")
            fx = pr.right + 20
            size = f"{t.size[0]}×{t.size[1]} px" if t.size else "?"
            info = [f"id {t.id} · key {t.key}", f"{size} · {t.n_checkpoints if t.n_checkpoints is not None else '?'} checkpoints",
                    f"start {t.start} at {t.start_angle}°", os.path.basename(t.image)]
            for i, line in enumerate(info):
                theme.text(s, line, (fx, pr.y + 136 + 18 * i), 12, theme.MUTED)
            v = self.admin.status(t.key)
            vy = pr.bottom + 14
            if v:
                theme.text(s, f"Validator: {v.status}", (pr.x, vy), 14, STATUS_COLORS[v.status], bold=True)
                items = [(theme.BAD, e) for e in v.errors] + [(theme.WARN, w) for w in v.warnings] + \
                        [(theme.MUTED, n) for n in v.notes]
                for i, (color, line) in enumerate(items[:4]):
                    theme.text(s, ("• " + line)[:70], (pr.x, vy + 20 + 17 * i), 12, color)
                if len(items) > 4:
                    theme.text(s, f"... and {len(items) - 4} more", (pr.x, vy + 20 + 17 * 4), 12, theme.FAINT)
            else:
                theme.text(s, "Validator: checking...", (pr.x, vy), 14, theme.FAINT)
            self.b_remove.label = "Click again to remove" if time.time() < self.confirm_remove_until else "Remove track"
            for w in self.track_widgets[:9]:
                w.draw(s, self.ui)
        else:
            theme.text(s, "No tracks yet: add one on the right.", d.center, 14, theme.MUTED, "center")

        a = theme.panel(s, self.add_panel, "Add tracks")
        theme.text(s, "Draw on an 8000×8000 canvas (S saves as 'custom').", (a.x, a.y + 4), 12, theme.MUTED)
        theme.text(s, "IMPORT AN IMAGE", (a.x, self.add_panel.y + 106), 12, theme.TEXT, bold=True)
        theme.text(s, "GENERATE RANDOM LOOPS", (a.x, self.add_panel.y + 340), 12, theme.TEXT, bold=True)
        for w in self.track_widgets[9:]:
            w.draw(s, self.ui)

    def _draw_console(self) -> None:
        s = self.screen
        _, rect = self._areas()
        content = theme.panel(s, rect, "Output")
        busy = self.runner.running
        self.b_start.visible, self.b_stop.visible = not busy, busy
        self.b_start.enabled = not self.settings.problems()
        for w in (self.b_start, self.b_stop, self.b_clear):
            w.draw(s, self.ui)
        cmd = " ".join(self.settings.argv(python="python"))
        theme.text(s, "$ " + cmd, (content.x, rect.y + 34), 13, theme.ACCENT, mono=True)
        lines = self.runner.output((content.h - 40) // 16)
        if not lines:
            hint = "Training output appears here. In Window mode the training window opens separately."
            theme.text(s, hint, (content.x, rect.y + 62), 13, theme.FAINT)
        clip = s.get_clip()
        s.set_clip(pygame.Rect(content.x, rect.y + 56, content.w - 200, content.bottom - rect.y - 56))
        for i, line in enumerate(lines):
            theme.text(s, line, (content.x, rect.y + 60 + 16 * i), 13, theme.TEXT, mono=True)
        s.set_clip(clip)

    # ------------------------------------------------------------------

    def step(self) -> None:
        """One frame: events, job status, drawing."""
        for event in pygame.event.get():
            self.handle(event)
        self._poll_job()
        self.draw()

    def run(self) -> None:
        while self.running:
            self.step()
            self.clock.tick(30)
        if self.runner.running and self.job_kind == "train":
            self.runner.stop()
        self.settings.save(self.settings_path)
        pygame.quit()
