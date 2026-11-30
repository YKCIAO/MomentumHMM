from __future__ import annotations

from datetime import datetime
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import os

import pandas as pd
import numpy as np
from src.utils.provenance import input_provenance, read_json, verify_digest, require_new_run, file_digest

from src.config import ExperimentConfig
from src.hmm.decode import decode_hmm, split_sequence_by_lengths
from src.hmm.metrics import compute_subject_level_metrics
from src.hmm.model import fit_categorical_hmm
from src.utils.io_utils import ensure_dir, load_npz, save_json, save_npz


def log_step(message: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {message}", flush=True)


def load_subject_metadata(cfg: ExperimentConfig, n_subjects_expected: int) -> pd.DataFrame:
    """
    Load subject metadata from metadata.csv or dataset.npz.

    Priority:
        1. cfg.paths.metadata_csv
        2. cfg.paths.dataset_npz

    The row order must match the subject order used to build the symbolic sequences.
    """
    metadata_csv = getattr(cfg.paths, "metadata_csv", None)
    dataset_npz = getattr(cfg.paths, "dataset_npz", None)

    df = None

    if metadata_csv is not None and Path(metadata_csv).exists():
        log_step(f"Loading subject metadata from CSV: {metadata_csv}")
        df = pd.read_csv(metadata_csv, dtype={"ID": str})

    elif dataset_npz is not None and Path(dataset_npz).exists():
        log_step(f"Loading subject metadata from NPZ: {dataset_npz}")
        data = load_npz(dataset_npz)

        required_keys = {"id", "age", "gender"}
        missing_keys = required_keys - set(data.keys())
        if missing_keys:
            raise KeyError(f"dataset.npz missing keys: {missing_keys}")

        df = pd.DataFrame({
            "ID": data["id"],
            "Age": data["age"],
            "Gender": data["gender"],
        })

    else:
        raise FileNotFoundError(
            "No subject metadata source found. "
            "Please provide cfg.paths.metadata_csv or cfg.paths.dataset_npz."
        )

    required_cols = ["ID", "Age", "Gender"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Metadata missing required column: {col}")

    df = df.reset_index(drop=True)

    if len(df) != n_subjects_expected:
        raise ValueError(
            f"Metadata row count ({len(df)}) does not match "
            f"number of subjects in lengths ({n_subjects_expected})."
        )

    df["ID"] = df["ID"].astype("string").str.strip()
    if df["ID"].isna().any() or df["ID"].eq("").any() or df["ID"].duplicated().any():
        raise ValueError("Missing or duplicate subject ID.")
    df["Age"] = pd.to_numeric(df["Age"], errors="raise")
    if not np.isfinite(df["Age"]).all():
        raise ValueError("Missing/nonfinite age.")
    if not dataset_npz or not Path(dataset_npz).exists():
        raise ValueError("dataset.npz is required to verify subject order against timeseries.npy.")
    with np.load(dataset_npz, allow_pickle=True) as bundle:
        ids = np.asarray(bundle["id"]).astype(str)
        bundled_age = np.asarray(bundle["age"], dtype=float)
        if not np.allclose(df["Age"].to_numpy(dtype=float), bundled_age, rtol=1e-12, atol=1e-10):
            raise ValueError("Metadata ages differ from dataset.npz.")
        raw = np.load(cfg.paths.input_data, mmap_mode="r")
        bundled = bundle["timeseries"]
        if raw.shape != bundled.shape or not np.array_equal(raw, bundled):
            raise ValueError("timeseries.npy does not match dataset.npz.")
        if not np.array_equal(df["ID"].astype(str).to_numpy(), ids):
            raise ValueError("Metadata IDs do not match the bundled subject order.")
    return df


def run_single_hmm_task(
    symbolic_dir_str: str,
    hmm_root_str: str,
    n_hidden_states: int,
    hmm_cfg: dict,
    metadata_records: list[dict],
    save_posterior: bool = True,
) -> str:
    """
    Worker for one independent HMM task:
        one symbolic_dir + one K
    """
    symbolic_dir = Path(symbolic_dir_str)
    hmm_root = Path(hmm_root_str)
    metadata_df = pd.DataFrame(metadata_records)

    source_meta = read_json(symbolic_dir / "symbolic_meta.json")
    verify_digest(symbolic_dir / "hmm_ready_sequence.npz", source_meta.get("sequence_sha256"))
    verify_digest(symbolic_dir / "symbolic_outputs.npz", source_meta.get("symbolic_sha256"))
    out_dir = hmm_root / symbolic_dir.name / f"K_{n_hidden_states}"
    require_new_run(out_dir)
    symbolic_data = load_npz(symbolic_dir / "hmm_ready_sequence.npz")
    sequence_subject_ids = symbolic_data["sequence_subject_ids"]
    sequence_roi_ids = symbolic_data["sequence_roi_ids"]

    obs = symbolic_data["obs"]
    lengths = symbolic_data["lengths"]

    model = fit_categorical_hmm(
        obs=obs,
        lengths=lengths,
        n_hidden_states=n_hidden_states,
        n_iter=hmm_cfg["n_iter"],
        tol=hmm_cfg["tol"],
        random_state=hmm_cfg["random_state"],
        verbose=hmm_cfg["verbose"],
    )

    decoded = decode_hmm(model, obs, lengths, save_posterior=save_posterior)

    subject_roi_state_seqs = split_sequence_by_lengths(
        decoded["state_sequence"],
        lengths,
    )

    n_subjects = len(metadata_df)
    n_rois = int(sequence_roi_ids.max()) + 1

    metrics = compute_subject_level_metrics(
        state_seqs=subject_roi_state_seqs,
        sequence_subject_ids=sequence_subject_ids,
        sequence_roi_ids=sequence_roi_ids,
        n_subjects=n_subjects,
        n_rois=n_rois,
        n_hidden_states=n_hidden_states,
    )

    out_dir = ensure_dir(hmm_root / symbolic_dir.name / f"K_{n_hidden_states}")

    # ---------- Save main HMM outputs ----------
    save_dict = {
        "startprob_": model.startprob_,
        "transmat_": model.transmat_,
        "emissionprob_": model.emissionprob_,

        "state_sequence": decoded["state_sequence"],

        "FO": metrics["FO"],
        "MDT": metrics["MDT"],
        "Visits": metrics["Visits"],

        "FO_roi": metrics["FO_roi"],
        "MDT_roi": metrics["MDT_roi"],
        "Visits_roi": metrics["Visits_roi"],

        "lengths": lengths,
        "sequence_subject_ids": sequence_subject_ids,
        "sequence_roi_ids": sequence_roi_ids,

        "subject_ids": metadata_df["ID"].astype(str).to_numpy(dtype=object),
        "subject_age": metadata_df["Age"].to_numpy(),
        "subject_gender": metadata_df["Gender"].astype(str).to_numpy(dtype=object),
    }

    # posterior may be large; save only when needed
    if save_posterior:
        save_dict["posterior"] = decoded["posterior"].astype("float32", copy=False)

    save_npz(out_dir / "hmm_results.npz", **save_dict)

    # ---------- Save subject-level CSV ----------
    subject_rows = []
    n_subjects = len(metadata_df)

    for subj_idx in range(n_subjects):
        subject_sequence_mask = (
                sequence_subject_ids == subj_idx
        )

        subject_total_timepoints = int(
            lengths[subject_sequence_mask].sum()
        )
        row = {
            "subject_index": subj_idx,
            "ID": str(metadata_df.loc[subj_idx, "ID"]),
            "Age": metadata_df.loc[subj_idx, "Age"],
            "Gender": metadata_df.loc[subj_idx, "Gender"],
            "total_timepoints": subject_total_timepoints,
            "n_roi_sequences": int(subject_sequence_mask.sum()),
        }

        for state_idx in range(n_hidden_states):
            row[f"FO_state_{state_idx}"] = float(
                metrics["FO"][subj_idx, state_idx]
            )

            row[f"MDT_state_{state_idx}"] = float(
                metrics["MDT"][subj_idx, state_idx]
            )

            row[f"MDT_seconds_state_{state_idx}"] = metrics["MDT"][subj_idx, state_idx] * source_meta["temporal_sampling"]["effective_tr_seconds"]
            row[f"VisitRate_state_{state_idx}"] = metrics["Visits"][subj_idx, state_idx] / (subject_total_timepoints * source_meta["temporal_sampling"]["effective_tr_seconds"])
            row[f"Visits_state_{state_idx}"] = int(
                metrics["Visits"][subj_idx, state_idx]
            )

        subject_rows.append(row)

    subject_metrics_df = pd.DataFrame(subject_rows)
    subject_metrics_df.to_csv(out_dir / "subject_metrics.csv", index=False)

    # ---------- Save meta ----------
    save_json(
        out_dir / "hmm_meta.json",
        {
            "model_type": "CategoricalHMM",
            "symbolic_source_dir": str(symbolic_dir),
            "n_hidden_states": n_hidden_states,
            "n_iter": hmm_cfg["n_iter"],
            "tol": hmm_cfg["tol"],
            "random_state": hmm_cfg["random_state"],
            "verbose": hmm_cfg["verbose"],
            "logprob": float(decoded["logprob"]),
            **decoded["fit_diagnostics"],
            "source_provenance": source_meta,
            "results_sha256": file_digest(out_dir / "hmm_results.npz"),
            "n_subjects": int(len(metadata_df)),
            "n_sequences": int(len(lengths)),
            "n_rois": int(n_rois),
            "sequence_unit": "subject_roi",
            "save_posterior": bool(save_posterior),
            "subject_metrics_csv": str(out_dir / "subject_metrics.csv"),
        },
    )

    return f"Finished {symbolic_dir.name} | K={n_hidden_states}"


def fit_all_hmm_runs_parallel(
    cfg: ExperimentConfig,
    max_workers: int = 3,
    save_posterior: bool = True,
) -> None:
    """
    Parallel version:
        one worker = one symbolic_dir x one K
    """
    symbolic_root = Path(cfg.paths.symbolic_output_root)
    hmm_root = ensure_dir(cfg.paths.hmm_output_root)

    symbolic_dirs = [symbolic_root / f"dev_{d:.4f}__mom_{m:.4f}" for d in cfg.symbolic.deviation_thresholds for m in cfg.symbolic.momentum_thresholds]
    provenance = input_provenance(cfg)
    for path in symbolic_dirs:
        meta = read_json(path / "symbolic_meta.json")
        if any(meta.get(k) != v for k, v in provenance.items()):
            raise ValueError(f"Stale symbolic preprocessing: {path}")
    if len(symbolic_dirs) == 0:
        raise FileNotFoundError(f"No symbolic directories found under: {symbolic_root}")

    log_step(f"CPU count detected: {os.cpu_count()}")
    log_step(f"Found {len(symbolic_dirs)} symbolic runs under: {symbolic_root}")
    log_step(f"Using max_workers = {max_workers}")

    # We need one sample lengths first to verify metadata count.
    first_symbolic_data = load_npz(symbolic_dirs[0] / "hmm_ready_sequence.npz")

    first_subject_ids = first_symbolic_data[
        "sequence_subject_ids"
    ]

    n_subjects_expected = (
            int(first_subject_ids.max()) + 1
    )

    metadata_df = load_subject_metadata(
        cfg,
        n_subjects_expected=n_subjects_expected,
    )


    metadata_records = metadata_df.to_dict(orient="records")
    log_step(f"Subject metadata loaded successfully: {len(metadata_df)} subjects")

    hmm_cfg = {
        "n_iter": cfg.hmm.n_iter,
        "tol": cfg.hmm.tol,
        "random_state": cfg.hmm.random_state,
        "verbose": cfg.hmm.verbose,
    }

    tasks = []
    for symbolic_dir in symbolic_dirs:
        for n_hidden_states in cfg.hmm.n_hidden_states_values:
            tasks.append(
                {
                    "symbolic_dir_str": str(symbolic_dir),
                    "hmm_root_str": str(hmm_root),
                    "n_hidden_states": int(n_hidden_states),
                }
            )

    log_step(f"Submitting {len(tasks)} HMM tasks")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for task in tasks:
            futures.append(
                executor.submit(
                    run_single_hmm_task,
                    task["symbolic_dir_str"],
                    task["hmm_root_str"],
                    task["n_hidden_states"],
                    hmm_cfg,
                    metadata_records,
                    save_posterior,
                )
            )

        for task_idx, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            log_step(f"[{task_idx}/{len(futures)}] {result}")

    log_step("All parallel HMM runs completed successfully")