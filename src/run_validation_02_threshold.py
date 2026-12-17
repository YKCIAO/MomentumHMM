"""Validation 02: descriptive threshold characterization; no HMM fitting."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.threshold import main

if __name__ == "__main__":
    main()
