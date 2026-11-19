"""Training settings chosen in the launcher, and the ``main.py`` command they stand for."""

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from typing import List, Optional

SETTINGS_PATH = os.path.join("data", "launcher_settings.json")


@dataclass
class TrainSettings:
    train_ids: List[int] = field(default_factory=list)    # empty = the config's current_track
    eval_ids: List[int] = field(default_factory=list)
    headless: bool = False
    pop: Optional[int] = None                              # None = pop_size in neat_config.ini
    generations: int = 1000
    infinite: bool = False
    target_survival: float = 0.0
    eval_every: int = 5
    normalize_inputs: bool = False
    random_start: bool = False
    seed: Optional[int] = None
    reference_brain: Optional[str] = None

    def problems(self) -> List[str]:
        """Why these settings can't start a run (empty if they can)."""
        out = []
        overlap = set(self.train_ids) & set(self.eval_ids)
        if overlap:
            out.append(f"track {', '.join(map(str, sorted(overlap)))} is both a training and a held-out track")
        if self.pop is not None and self.pop < 2:
            out.append("need at least 2 cars")
        if self.generations < 1 and not self.infinite:
            out.append("need at least 1 generation")
        if self.eval_every < 1:
            out.append("held-out evaluation must run at least every generation")
        if self.reference_brain and not os.path.exists(self.reference_brain):
            out.append(f"reference brain {self.reference_brain} not found")
        return out

    def argv(self, python: str = sys.executable) -> List[str]:
        """The ``main.py`` command line for these settings."""
        cmd = [python, "main.py"]
        if len(self.train_ids) == 1:
            cmd += ["--track", str(self.train_ids[0])]
        elif self.train_ids:
            cmd += ["--tracks", ",".join(map(str, self.train_ids))]
        if self.headless:
            cmd.append("--headless")
        if self.pop is not None:
            cmd += ["--pop", str(self.pop)]
        if self.infinite:
            cmd.append("--infinite")
        elif self.generations != 1000:
            cmd += ["--generations", str(self.generations)]
        if self.target_survival > 0:
            cmd += ["--target-survival", f"{self.target_survival:g}"]
        if self.eval_ids:
            cmd += ["--eval-tracks", ",".join(map(str, self.eval_ids))]
            if self.eval_every != 5:
                cmd += ["--eval-every", str(self.eval_every)]
        if self.normalize_inputs:
            cmd.append("--normalize-inputs")
        if self.random_start:
            cmd.append("--random-start")
        if self.seed is not None:
            cmd += ["--seed", str(self.seed)]
        if self.reference_brain:
            cmd += ["--reference-brain", self.reference_brain]
        return cmd

    def save(self, path: str = SETTINGS_PATH) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str = SETTINGS_PATH) -> "TrainSettings":
        """The last saved settings, or the defaults (unknown keys are ignored)."""
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return cls()
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def drop_missing_tracks(self, n_tracks: int) -> None:
        """Forget track ids that no longer exist (after tracks were removed)."""
        self.train_ids = [i for i in self.train_ids if 0 <= i < n_tracks]
        self.eval_ids = [i for i in self.eval_ids if 0 <= i < n_tracks]


def available_brains(data_dir: str = "data") -> List[str]:
    """Brain files a reference car can use: data/edited/*.pkl and data/best_car_brain.pkl."""
    out = []
    edited = os.path.join(data_dir, "edited")
    if os.path.isdir(edited):
        out += sorted(os.path.join(edited, f) for f in os.listdir(edited) if f.endswith(".pkl"))
    best = os.path.join(data_dir, "best_car_brain.pkl")
    if os.path.exists(best):
        out.append(best)
    return out
