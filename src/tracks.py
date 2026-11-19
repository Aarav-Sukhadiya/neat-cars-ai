"""Tracks: the catalog in config/track_config.json, and tracks loaded ready to drive.

Everything that reads or writes the track config goes through here: training
(:class:`src.render.engine.Engine`), manual mode (``play.py``), ``tools/validate_track.py``
and the track-authoring tools (:func:`register_track`).

Entry fields (see docs/TRACKS.md):

* ``image`` (required): the visual track.
* ``mask`` (optional, defaults to ``image``): the collision surface.
* ``start_pos`` (required): the car's *centre* at the start.
* ``checkpoints`` (optional): checkpoint JSON. Absent means no checkpoints; named but
  missing is an error.
* ``start_angle`` (default :data:`DEFAULT_START_ANGLE`), ``max_frames`` (default
  :data:`DEFAULT_MAX_FRAMES`), ``name`` (default: the key).

Wall rule: a mask pixel is a wall when its red channel is above
:data:`WALL_RED_THRESHOLD`, so white and red are walls and black, grey and blue are road.
"""

import json
import os
from dataclasses import dataclass, field
from functools import cached_property
from typing import List, Optional

import numpy as np
import pygame

from src.render.track import Track

TRACK_CONFIG_PATH = "config/track_config.json"
DEFAULT_MAX_FRAMES = 7200        # 120 simulated seconds, what the track tools write
DEFAULT_START_ANGLE = 0
WALL_RED_THRESHOLD = 200


class TrackError(ValueError):
    """A track can't be found or loaded (bad id, missing field or file, unreadable image)."""


# ---------------------------------------------------------------------------
# Wall rule
# ---------------------------------------------------------------------------

def is_wall_color(color) -> bool:
    """Whether a mask pixel colour ``(r, g, b[, a])`` is a wall."""
    return color[0] > WALL_RED_THRESHOLD


def wall_map(mask_surface: pygame.Surface) -> np.ndarray:
    """C-contiguous ``(H, W)`` uint8 array of ``mask_surface``: 255 = wall, 0 = road."""
    r_shift = mask_surface.get_shifts()[0]
    packed = pygame.surfarray.array2d(mask_surface).T      # (W, H) -> (H, W)
    red = (packed >> r_shift) & 0xFF
    # The CUDA raycast kernel indexes [iy * width + ix], so force row-major layout.
    return np.ascontiguousarray((red > WALL_RED_THRESHOLD).astype(np.uint8) * 255)


# ---------------------------------------------------------------------------
# A loaded track
# ---------------------------------------------------------------------------

@dataclass
class LoadedTrack:
    """One config entry, with its images and checkpoints loaded."""
    key: str
    name: str
    image_path: str
    mask_path: str
    checkpoints_path: Optional[str]
    checkpoints: list
    start_centre: tuple          # car centre, as written in the config
    start_angle: float
    max_frames: int
    track: Track = field(repr=False)

    @property
    def width(self) -> int:
        return self.track.width

    @property
    def height(self) -> int:
        return self.track.height

    @property
    def start_pos(self) -> list:
        """Top-left corner of the car box at the start (the physics convention)."""
        from src.ai.vector_physics import CAR_SIZE_X, CAR_SIZE_Y
        return [self.start_centre[0] - CAR_SIZE_X / 2, self.start_centre[1] - CAR_SIZE_Y / 2]

    @property
    def lap_scale(self) -> float:
        """Fitness worth about one lap (1000 per checkpoint); 1 if there are none."""
        from src.ai.vector_physics import CHECKPOINT_REWARD
        return CHECKPOINT_REWARD * len(self.checkpoints) if self.checkpoints else 1.0

    @cached_property
    def wall_pixels(self) -> np.ndarray:
        """:func:`wall_map` of the collision mask, computed once."""
        return wall_map(self.track.mask_surface)


def _load_image(path: str, what: str, key: str) -> pygame.Surface:
    try:
        return pygame.image.load(path)
    except (pygame.error, FileNotFoundError) as e:
        hint = "" if pygame.image.get_extended() else \
            " (this pygame build has no PNG support; reinstall pygame-ce)"
        raise TrackError(f"Track '{key}': could not load {what} '{path}': {e}{hint}") from e


def load_entry(key: str, entry: dict) -> LoadedTrack:
    """Load one track entry (a dict shaped like a ``tracks`` value of the config).

    Raises :class:`TrackError` on a missing required field or an unreadable file.
    """
    for required in ("image", "start_pos"):
        if required not in entry:
            raise TrackError(f"Track '{key}' has no '{required}' in the track config.")
    image_path = entry["image"]
    mask_path = entry.get("mask", image_path)
    image = _load_image(image_path, "image", key)
    mask = image if mask_path == image_path else _load_image(mask_path, "mask", key)

    track = Track(*image.get_size())
    track.surface.blit(image, (0, 0))
    track.mask_surface.blit(mask, (0, 0))

    cps_path = entry.get("checkpoints")
    checkpoints = []
    if cps_path:
        try:
            with open(cps_path, "r") as f:
                checkpoints = json.load(f)
        except (OSError, ValueError) as e:
            raise TrackError(f"Track '{key}': could not read checkpoints '{cps_path}': {e}") from e

    centre = entry["start_pos"]
    return LoadedTrack(
        key=key, name=entry.get("name", key),
        image_path=image_path, mask_path=mask_path,
        checkpoints_path=cps_path, checkpoints=checkpoints,
        start_centre=(centre[0], centre[1]),
        start_angle=entry.get("start_angle", DEFAULT_START_ANGLE),
        max_frames=entry.get("max_frames", DEFAULT_MAX_FRAMES),
        track=track,
    )


# ---------------------------------------------------------------------------
# The catalog
# ---------------------------------------------------------------------------

class TrackCatalog:
    """The tracks in a config file. A track's id is its position in ``tracks``."""

    def __init__(self, path: str = TRACK_CONFIG_PATH):
        self.path = path
        try:
            with open(path, "r") as f:
                cfg = json.load(f)
        except (OSError, ValueError) as e:
            raise TrackError(f"Could not read track config '{path}': {e}") from e
        self.entries = cfg.get("tracks", {})
        self.current_key = cfg.get("current_track", "")

    @property
    def keys(self) -> List[str]:
        return list(self.entries)

    def key_for(self, track_id: int) -> str:
        keys = self.keys
        if not 0 <= track_id < len(keys):
            raise TrackError(f"Invalid track id {track_id}; choose 0-{len(keys) - 1}.")
        return keys[track_id]

    def keys_for(self, track_ids) -> List[str]:
        return [self.key_for(i) for i in track_ids]

    def load(self, key: str) -> LoadedTrack:
        if key not in self.entries:
            raise TrackError(f"No track '{key}' in '{self.path}'.")
        return load_entry(key, self.entries[key])

    def load_current(self) -> LoadedTrack:
        """The config's ``current_track``."""
        if self.current_key not in self.entries:
            raise TrackError(f"current_track '{self.current_key}' is not a track in '{self.path}'.")
        return self.load(self.current_key)

    def help_text(self) -> str:
        """``"Track ID: 0=Name, 1=Name, ..."`` for argparse help."""
        return "Track ID: " + ", ".join(f"{i}={e.get('name', k)}" for i, (k, e) in enumerate(self.entries.items()))


def track_help(path: str = TRACK_CONFIG_PATH, fallback: str = "Track ID to load") -> str:
    """:meth:`TrackCatalog.help_text`, or ``fallback`` if the config can't be read."""
    try:
        return TrackCatalog(path).help_text()
    except TrackError:
        return fallback


def register_track(key: str, fields: dict, defaults: dict = None,
                   config_path: str = TRACK_CONFIG_PATH) -> int:
    """Add or update the ``key`` entry of the track config and return its track id.

    ``fields`` (what the tool just generated: image, checkpoints, start pose ...) always
    overwrite. ``defaults`` only fill keys the entry doesn't have yet, so re-saving a
    track keeps settings the user added or tuned (``mask``, ``max_frames``, ``name``).
    Other entries, their order (= track ids) and ``current_track`` are left untouched.
    """
    cfg = {"tracks": {}}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = json.load(f)
    entry = cfg.setdefault("tracks", {}).setdefault(key, {})
    for k, v in (defaults or {}).items():
        entry.setdefault(k, v)
    entry.update(fields)

    os.makedirs(os.path.dirname(config_path) or ".", exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    return list(cfg["tracks"]).index(key)


def set_current_track(key: str, config_path: str = TRACK_CONFIG_PATH) -> None:
    """Make ``key`` the track used when no track id is given."""
    with open(config_path, "r") as f:
        cfg = json.load(f)
    if key not in cfg.get("tracks", {}):
        raise TrackError(f"No track '{key}' in '{config_path}'.")
    cfg["current_track"] = key
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)


def unregister_track(key: str, config_path: str = TRACK_CONFIG_PATH, delete_files: bool = False) -> dict:
    """Remove ``key`` from the track config and return its entry.

    Later tracks' ids shift down by one. If it was ``current_track``, the first remaining
    track becomes current. With ``delete_files``, its image / mask / checkpoint files are
    deleted too, unless another track uses them.
    """
    with open(config_path, "r") as f:
        cfg = json.load(f)
    tracks = cfg.get("tracks", {})
    if key not in tracks:
        raise TrackError(f"No track '{key}' in '{config_path}'.")
    entry = tracks.pop(key)
    if cfg.get("current_track") == key:
        cfg["current_track"] = next(iter(tracks), "")
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    if delete_files:
        in_use = {v for e in tracks.values() for k, v in e.items() if k in ("image", "mask", "checkpoints")}
        for name in ("image", "mask", "checkpoints"):
            path = entry.get(name)
            if path and path not in in_use and os.path.exists(path):
                os.remove(path)
    return entry
