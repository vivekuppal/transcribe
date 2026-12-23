"""Starts Transcribe, as in version 1.0.0. The program is main.py in the folder of the repository now."""

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parents[2] / "src")

from transcribe.main import main    # noqa: E402 pylint: disable=wrong-import-position

if __name__ == "__main__":
    main()
