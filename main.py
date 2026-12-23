"""Starts Transcribe: python main.py. The code is in src/transcribe."""

import sys
from pathlib import Path

sys.path[0] = str(Path(__file__).resolve().parent / "src")

from transcribe.main import main    # noqa: E402 pylint: disable=wrong-import-position

if __name__ == "__main__":
    main()
