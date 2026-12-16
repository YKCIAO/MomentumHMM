"""Validation 06: synthetic state recovery, with paired model controls.

Run from repository root: python -m src.run_validation_06_simulation --quick
See docs/validation_06_simulation.md for full configuration and interpretation.
"""
from pathlib import Path
import sys

# Support both the project's direct script entry style and module execution.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.simulation import main

if __name__ == "__main__":
    main()
