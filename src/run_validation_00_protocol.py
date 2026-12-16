"""Validation 00: create a reproducible cohort split and analysis protocol."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.protocol import main

if __name__ == "__main__":
    main()
