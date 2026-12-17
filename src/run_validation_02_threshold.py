"""Validation 02: descriptive threshold characterization; no HMM fitting.

Edit LOCAL_SETTINGS below and run/debug this file directly in PyCharm.
Explicit command-line arguments bypass LOCAL_SETTINGS entirely.
"""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.threshold import main
from src.validation.entry_args import resolve_argv

# ---- Local parameters (PyCharm Run/Debug; no CLI arguments needed) ----
LOCAL_SETTINGS = {
    "protocol_dir": None,  # Required: actual output directory of Validation 00
    "output": None,        # New output directory, or None for a timestamp
    "local_details": False,  # True exports compressed recording-by-ROI rows
}

# Thresholds, data paths, and preprocessing are read from the frozen 00 protocol.
# Do not override them here: changing the candidate grid requires a new protocol.

if __name__ == "__main__":
    main(resolve_argv(LOCAL_SETTINGS))
