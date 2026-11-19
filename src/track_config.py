"""Registering tracks in config/track_config.json (shared by the track-authoring tools)."""

import json
import os

TRACK_CONFIG_PATH = "config/track_config.json"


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
