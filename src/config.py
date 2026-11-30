from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal


@dataclass
class PathConfig:
    input_data: str
    symbolic_output_root: str
    hmm_output_root: str
    score_output_root: str
    figure_output_root: str
    metadata_csv: str
    dataset_npz: str
    roi_mapping_xlsx: str


@dataclass
class PreprocessConfig:
    standardize_method: Literal["zscore", "robust"]
    smooth: bool
    smooth_window: int
    center_diff_on_diff_series: bool
    fill_first_diff: Literal["zero", "repeat", "drop"]

    # Optional temporal harmonization branch.
    # Applied BEFORE smoothing and standardization.
    downsample: bool = False
    source_tr_seconds: float = 2.0
    target_tr_seconds: float = 2.0
    resample_max_denominator: int = 1000


@dataclass
class SymbolicConfig:
    deviation_thresholds: List[float]
    momentum_thresholds: List[float]


@dataclass
class HMMConfig:
    n_hidden_states_values: List[int]
    n_iter: int
    tol: float
    random_state: int
    verbose: bool


@dataclass
class GaussianHMMConfig:
    enabled: bool = False
    output_subdir: str = "gaussian_hmm_results"
    sequence_layout: Literal[
        "subject_roi",
        "whole_brain",
    ] = "subject_roi"
    observation_mode: Literal[
        "deviation",
        "momentum",
        "deviation_momentum",
    ] = "deviation_momentum"
    covariance_type: Literal["diag", "full", "spherical", "tied"] = "diag"
    min_covar: float = 1e-3
    n_iter: int = 200
    tol: float = 0.0001
    random_state: int = 188
    verbose: bool = False


@dataclass
class ScoreConfig:
    weights: Dict[str, float]
    normalize_scores_across_runs: bool

    quality_weight: float
    age_weight: float
    age_top_k: int

    min_state_fo: float
    short_mdt_threshold: float
    model_family: Literal["categorical", "gaussian"] = "categorical"
    selected_run_dir: str = ""


@dataclass
class VisualizationConfig:
    dpi: int
    fig_format: Literal["png", "pdf", "svg"]
    top_n_score_runs: int
    show_titles: bool
    save_symbolic_distribution: bool
    save_transition_matrix: bool
    save_fo_bar: bool
    save_mdt_bar: bool
    save_score_bar: bool


@dataclass
class ExperimentConfig:
    paths: PathConfig
    preprocess: PreprocessConfig
    symbolic: SymbolicConfig
    hmm: HMMConfig
    gaussian_hmm: GaussianHMMConfig
    score: ScoreConfig
    visualization: VisualizationConfig


def load_experiment_config(config_path: str | Path) -> ExperimentConfig:
    config_path = Path(config_path)
    with open(config_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    return ExperimentConfig(
        paths=PathConfig(**raw["paths"]),
        preprocess=PreprocessConfig(**raw["preprocess"]),
        symbolic=SymbolicConfig(**raw["symbolic"]),
        hmm=HMMConfig(**raw["hmm"]),
        gaussian_hmm=GaussianHMMConfig(**raw.get("gaussian_hmm", {})),
        score=ScoreConfig(**raw["score"]),
        visualization=VisualizationConfig(**raw["visualization"]),
    )
