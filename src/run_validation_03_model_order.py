"""Validation 03: development-only model-order sensitivity.

Edit LOCAL_SETTINGS and Run/Debug in PyCharm; CLI args bypass this block.
"""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from src.validation.model_order import main
from src.validation.entry_args import resolve_argv

LOCAL_SETTINGS = {
    "protocol_dir": None,  # required: Validation 00 output directory
    "threshold_dir": None, # required: corresponding Validation 02 output directory
    "output": None,        # new directory; None generates a timestamp

    "cohorts": None,       # None: both; ["OASIS"] or ["HCP"]: one cohort

    # None uses the full frozen grid. Use [7] for the initial fixed-K run.
    "k_values": None,
    "deviation_grid": None,  # optional subset of frozen thresholds
    "momentum_grid": None,

    "folds": 2,    # grouped inner CV on development data only
    "threads": 1,
    "max_fits": 200,
    "dry_run": True,  # Preview first; set False to fit models.
}

if __name__ == "__main__":
    main(resolve_argv(LOCAL_SETTINGS))
