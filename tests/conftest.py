import os
import sys

# Headless SDL so the suite runs without a display (CI, SSH, ...).
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ---------------------------------------------------------------------------
# Guard: no test may modify the repo's real config or saved brains. (A test that
# patched json.dump globally once truncated config/track_config.json.)
# ---------------------------------------------------------------------------
import glob
import hashlib

import pytest

_PROTECTED = ["config/track_config.json", "config/neat_config.ini", "data/*.pkl", "data/tracks/*.json"]


def _snapshot():
    out = {}
    for pattern in _PROTECTED:
        for path in glob.glob(os.path.join(ROOT, pattern)):
            with open(path, "rb") as f:
                out[path] = hashlib.sha256(f.read()).hexdigest()
    return out


@pytest.fixture(autouse=True)
def _protect_repo_files():
    before = _snapshot()
    yield
    after = _snapshot()
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    assert not changed, f"test modified real repo files: {changed}"
