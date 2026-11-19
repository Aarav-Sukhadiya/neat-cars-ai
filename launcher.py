"""Start training and manage tracks from a window.

    python launcher.py

See docs/USER_GUIDE.md ("The launcher").
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))     # main.py, tools/ and data/ are relative

from src.launcher.app import LauncherApp  # noqa: E402

if __name__ == "__main__":
    LauncherApp().run()
