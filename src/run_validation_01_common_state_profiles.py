"""Validation 01: common state profiles and synthetic matching checks.

Edit LOCAL_SETTINGS and Run/Debug in PyCharm; CLI args bypass this block.
"""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from src.validation.common_state_profiles import main
from src.validation.entry_args import resolve_argv

LOCAL_SETTINGS = {
    "protocol_dir": None,  # optional actual Validation 00 output; reads only the profile grid
    "output": None,       # new output directory; None generates a timestamp
    "seed": 188,
}

if __name__ == "__main__":
    main(resolve_argv(LOCAL_SETTINGS))
