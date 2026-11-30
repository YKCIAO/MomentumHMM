from __future__ import annotations

import json
import argparse
from pathlib import Path

from config import load_experiment_config
from evaluation.runner import get_score_output_dir
from mapping.state_roi_mapping import (
    compute_state_roi_mapping,
)


CONFIG_PATH = "configs/experiment_config.json"
RANK = 1
TOP_N = 15


def load_ranked_run(
    score_json: Path,
    rank: int = 1,
) -> dict:
    with open(
        score_json,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    runs = data["runs"]

    if rank < 1 or rank > len(runs):
        raise ValueError(
            f"Rank {rank} is outside 1..{len(runs)}"
        )

    return runs[rank - 1]


def main():
    cfg = load_experiment_config(CONFIG_PATH)

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=cfg.score.selected_run_dir)
    parser.add_argument("--rank", type=int, default=None, help="Explicit exploratory selection by rank")
    args = parser.parse_args()
    if args.run_dir and args.rank is not None:
        parser.error("Choose either --run-dir or --rank")
    if not args.run_dir and args.rank is None:
        parser.error("Specify --run-dir or explicitly choose --rank")
    score_json = (
        get_score_output_dir(cfg)
        / "score_ranking.json"
    )

    run = ({"run_dir": args.run_dir, "n_hidden_states": int(Path(args.run_dir).name.removeprefix("K_"))} if args.run_dir else load_ranked_run(score_json, rank=args.rank))

    run_dir = Path(run["run_dir"])
    k_value = int(run["n_hidden_states"])

    print(
        f"Mapping: "
        f"{run.get('run_label', run_dir.name)}, "
        f"K={k_value}"
    )

    result = compute_state_roi_mapping(
        cfg=cfg,
        run_dir=run_dir,
        k_value=k_value,
        model_family=cfg.score.model_family,
        top_n=TOP_N,
    )

    print("State-to-ROI mapping completed.")
    print(f"Excel: {result['excel_path']}")


if __name__ == "__main__":
    main()
