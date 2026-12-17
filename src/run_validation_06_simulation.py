"""Validation 06: synthetic state recovery, with paired model controls.

Edit LOCAL_SETTINGS below and run/debug this file directly in PyCharm.
Explicit command-line arguments bypass LOCAL_SETTINGS entirely.
"""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.simulation import main
from src.validation.entry_args import resolve_argv

# ---- Local parameters (PyCharm Run/Debug; no CLI arguments needed) ----
LOCAL_SETTINGS = {
    "config": None,
    "output": None,
    "quick": True,  # Safe smoke test; set False to use the dimensions/grid below.

    # Small development benchmark (not the full CLI default).
    "subjects": 10,
    "rois": 5,
    "timepoints": 200,
    "k": 3,
    "stay": 0.9,
    "repetitions": 5,
    "seed": 20261216,
    "test_fraction": 0.3,
    "scenarios": ["gaussian", "autoregressive", "mixed", "null"],
    "snr_db": [float("inf"), 10.0, 0.0],
    "deviation_grid": [0.7, 0.9, 1.1],
    "momentum_grid": [0.7, 0.9, 1.1],

    "starts": 1,
    "n_iter": None,       # None uses the experiment config
    "tol": None,
    "use_config_smoothing": False,
    "save_data": False,
    "noninferiority_margin": None,
    "bootstrap": 2000,
    "threads": 1,
}

if __name__ == "__main__":
    main(resolve_argv(LOCAL_SETTINGS))
