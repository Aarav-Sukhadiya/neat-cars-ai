"""What the launcher's Tracks tab needs: track info, thumbnails, validation, edits, and
the commands that run the track tools.

Thumbnails and validation load full-size track images (up to 8000 px), so they are made
on a background thread; :class:`TrackAdmin` hands out whatever is ready.
"""

import importlib.util
import os
import sys
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional

import pygame

from src.tracks import (TRACK_CONFIG_PATH, TrackCatalog, TrackError, load_entry, register_track,
                        set_current_track, unregister_track)

THUMB = 220                 # thumbnail size (square, px)
TRACK_IMAGE_DIR = os.path.join("assets", "tracks")


@dataclass
class TrackInfo:
    id: int
    key: str
    name: str
    image: str
    checkpoints_path: Optional[str]
    n_checkpoints: Optional[int] = None
    size: Optional[tuple] = None
    max_frames: int = 0
    start: Optional[list] = None
    start_angle: float = 0
    is_current: bool = False


@dataclass
class Validation:
    status: str                  # "OK", "WARN", "FAIL"
    errors: List[str]
    warnings: List[str]
    notes: List[str]


def _validator():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "validate_track.py")
    spec = importlib.util.spec_from_file_location("validate_track", os.path.abspath(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TrackAdmin:
    def __init__(self, config_path: str = TRACK_CONFIG_PATH):
        self.config_path = config_path
        self.tracks: List[TrackInfo] = []
        self.thumbs: Dict[str, pygame.Surface] = {}
        self.previews: Dict[str, pygame.Surface] = {}      # thumbnail with checkpoints and start pose
        self.validation: Dict[str, Validation] = {}
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self.error: Optional[str] = None
        self.reload()

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def reload(self) -> None:
        """Re-read the config, and (re)make thumbnails and validation in the background."""
        try:
            catalog = TrackCatalog(self.config_path)
        except TrackError as e:
            self.error, self.tracks = str(e), []
            return
        self.error = None
        tracks = []
        for i, (key, e) in enumerate(catalog.entries.items()):
            tracks.append(TrackInfo(i, key, e.get("name", key), e.get("image", ""), e.get("checkpoints"),
                                    max_frames=e.get("max_frames", 7200), start=e.get("start_pos"),
                                    start_angle=e.get("start_angle", 0), is_current=key == catalog.current_key))
        self.tracks = tracks
        with self._lock:
            self.thumbs.clear()
            self.previews.clear()
            self.validation.clear()
        self._worker = threading.Thread(target=self._prepare, args=(catalog, tracks), daemon=True)
        self._worker.start()

    def _prepare(self, catalog, tracks) -> None:
        validate = _validator().validate
        for t in tracks:
            entry = catalog.entries.get(t.key, {})
            try:
                loaded = load_entry(t.key, entry)
                t.size, t.n_checkpoints = (loaded.width, loaded.height), len(loaded.checkpoints)
                thumb = pygame.transform.smoothscale(loaded.track.surface, (THUMB, THUMB))
                preview = thumb.copy()
                sx, sy = THUMB / loaded.width, THUMB / loaded.height
                for i, cp in enumerate(loaded.checkpoints):
                    pygame.draw.line(preview, (72, 214, 138) if i == 0 else (255, 160, 60),
                                     (cp[0] * sx, cp[1] * sy), (cp[2] * sx, cp[3] * sy), 1)
                cx, cy = loaded.start_centre
                pygame.draw.circle(preview, (86, 156, 255), (int(cx * sx), int(cy * sy)), 4)
            except TrackError as e:
                thumb = preview = None
                with self._lock:
                    self.validation[t.key] = Validation("FAIL", [str(e)], [], [])
                continue
            notes = []
            errors, warnings = validate(t.key, entry, notes)
            with self._lock:
                self.thumbs[t.key], self.previews[t.key] = thumb, preview
                self.validation[t.key] = Validation("FAIL" if errors else ("WARN" if warnings else "OK"),
                                                    errors, warnings, notes)

    def ready(self) -> bool:
        return self._worker is None or not self._worker.is_alive()

    def wait(self, timeout: float = 60) -> None:
        if self._worker:
            self._worker.join(timeout)

    def thumb(self, key: str, preview: bool = False) -> Optional[pygame.Surface]:
        with self._lock:
            return (self.previews if preview else self.thumbs).get(key)

    def status(self, key: str) -> Optional[Validation]:
        with self._lock:
            return self.validation.get(key)

    def unregistered_images(self) -> List[str]:
        """Images in assets/tracks/ that no track uses yet (candidates to import)."""
        if not os.path.isdir(TRACK_IMAGE_DIR):
            return []
        used = {os.path.normpath(t.image) for t in self.tracks}
        return sorted(os.path.join(TRACK_IMAGE_DIR, f) for f in os.listdir(TRACK_IMAGE_DIR)
                      if f.lower().endswith((".png", ".bmp", ".jpg", ".jpeg"))
                      and os.path.normpath(os.path.join(TRACK_IMAGE_DIR, f)) not in used)

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------

    def update(self, key: str, name: Optional[str] = None, max_frames: Optional[int] = None) -> None:
        fields = {}
        if name is not None and name.strip():
            fields["name"] = name.strip()
        if max_frames is not None:
            if max_frames < 60:
                raise ValueError("an episode must be at least 60 frames (1 second)")
            fields["max_frames"] = int(max_frames)
        if fields:
            register_track(key, fields, config_path=self.config_path)
        self.reload()

    def set_current(self, key: str) -> None:
        set_current_track(key, self.config_path)
        self.reload()

    def remove(self, key: str, delete_files: bool = False) -> dict:
        entry = unregister_track(key, self.config_path, delete_files=delete_files)
        self.reload()
        return entry

    # ------------------------------------------------------------------
    # Tool commands (run by the launcher's Runner)
    # ------------------------------------------------------------------

    @staticmethod
    def cmd_test_drive(track_id: int) -> List[str]:
        return [sys.executable, "play.py", "--track", str(track_id), "--crash"]

    @staticmethod
    def cmd_rebuild(track_id: int) -> List[str]:
        return [sys.executable, "tools/rebuild_checkpoints.py", str(track_id)]

    @staticmethod
    def cmd_edit_checkpoints(image: str) -> List[str]:
        return [sys.executable, "tools/manual_checkpoint_tool.py", image]

    @staticmethod
    def cmd_draw_new() -> List[str]:
        return [sys.executable, "tools/track_editor.py"]

    @staticmethod
    def cmd_auto_import(image: str) -> List[str]:
        return [sys.executable, "tools/auto_import.py", image]

    @staticmethod
    def cmd_generate(difficulty: str, count: int, seed: int) -> List[str]:
        return [sys.executable, "tools/generate_tracks.py", "--difficulty", difficulty,
                "--count", str(count), "--seed", str(seed)]

    @staticmethod
    def cmd_diagnose(track_id: int, generations: int = 8) -> List[str]:
        return [sys.executable, "tools/diagnose_tracks.py", str(track_id), "--generations", str(generations)]
