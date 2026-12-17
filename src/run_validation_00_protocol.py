"""Validation 00: create a reproducible cohort split and analysis protocol.

Edit LOCAL_SETTINGS below and run/debug this file directly in PyCharm.
Explicit command-line arguments bypass LOCAL_SETTINGS entirely.
"""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation.protocol import main
from src.validation.entry_args import resolve_argv

# ---- Local parameters (PyCharm Run/Debug; no CLI arguments needed) ----
LOCAL_SETTINGS = {
    # Required: each directory contains timeseries.npy, metadata.csv, dataset.npz.
    "hcp_dir": None,                # e.g. "/absolute/path/to/HCP-A"
    "oasis_dir": None,              # e.g. "/absolute/path/to/OASIS3"
    "hcp_age_unit": None,           # "years" or "months" (verify metadata)
    "oasis_age_unit": None,         # "years" or "months" (verify metadata)

    # Participant/family grouping: use actual metadata column names.
    "hcp_group_column": None,
    "oasis_group_column": None,
    "assume_independent_ids": False,  # True ONLY if ungrouped IDs are independent

    # Data and output paths; None uses the existing parser default.
    "config": None,                 # defaults to src/configs/experiment_config.json
    "output": None,                 # new directory; None generates a timestamp
    "roi_order_file": None,
    "confirm_roi_order": False,     # True only after confirming matching atlas/order

    # Sampling and split.
    "hcp_tr": 0.8,
    "oasis_tr": 2.2,
    "target_tr": 2.2,
    "expected_rois": 278,
    "age_min": None,
    "age_max": None,
    "age_bin_years": 10,
    "test_fraction": 0.3,
    "seed": 188,

    # Planned later validations (00 records these; it does not fit HMMs).
    "primary_k": 7,
    "starts": 3,
    "seed_repeats": 10,
    "split_repeats": 10,
    "bootstrap": 2000,
    "simulation_policy": "deferred",
    "simulation_ari_margin": None,
    "reliability_margin": None,
    "min_matched_similarity": None,
    "min_match_coverage": None,
    "min_specificity": None,
    "confirm_criteria": False,      # do not assert unconfirmed evaluation criteria
}

if __name__ == "__main__":
    main(resolve_argv(LOCAL_SETTINGS))
