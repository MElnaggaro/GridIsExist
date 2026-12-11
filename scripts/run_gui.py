"""Entry-point script to launch the interactive Pygame RL Studio.

Usage:
    python scripts/run_gui.py
    python -m src.gui
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gui.app import launch_gui  # noqa: E402

if __name__ == "__main__":
    launch_gui()
