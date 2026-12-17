"""Validation 02: describe symbolic observations on frozen development data only."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import tempfile
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.preprocessing_pipeline import build_symbolic_representation
from src.preprocessing.downsampling import resample_timeseries
from src.symbolic.encoding import pair_to_fixed_category
from src.symbolic.thresholding import trinarize
from src.utils.provenance import file_digest, verify_digest

ROOT = Path(__file__).resolve().parents[2]
METRICS = ("entropy_normalized", "effective_symbols", "dominant_fraction",
           "center_fraction", "observed_symbols", "switching_rate",
           "single_symbol", "deviation_constant", "momentum_constant")


def grid_values(settings):
    grids = [settings[k] for k in ("deviation_thresholds", "momentum_thresholds")]
    for values in grids:
        a = np.asarray(values, dtype=float)
        if a.ndim != 1 or not a.size or not np.isfinite(a).all() or (a < 0).any() or len(set(a)) != len(a):
            raise ValueError("Invalid frozen threshold grid.")
    return list(product(*[sorted(map(float, v)) for v in grids]))


def features(raw, cohort, support):
    """Same preprocessing as the production pipeline, with protocol-defined crop."""
    pp = support["preprocessing"]
    x = resample_timeseries(raw, cohort["source_tr_seconds"],
                            support["target_tr_seconds"], pp["resample_max_denominator"])
    n = support["common_samples_before_differencing"]
    if x.shape[-1] < n:
        raise ValueError("Resampled recording shorter than frozen common support.")
    result = build_symbolic_representation(
        x[..., :n], standardize_method=pp["standardize_method"], smooth=pp["smooth"],
        smooth_window=pp["smooth_window"],
        center_diff_on_diff_series=pp["center_diff_on_diff_series"],
        fill_first_diff=pp["fill_first_diff"], deviation_threshold=0.0,
        momentum_threshold=0.0, downsample=False)
    a, b = result["x_std"], result["dx_std"]
    if a.shape != b.shape or a.shape[-1] != support["common_samples_observed"] or a.shape[-1] < 2:
        raise ValueError("Unexpected aligned feature support.")
    return a[0], b[0]


def metrics(counts, switches, opportunities):
    """Vectorized statistics for (..., 9) counts; switch denominator excludes boundaries."""
    counts = np.asarray(counts)
    total = counts.sum(axis=-1, keepdims=True)
    if counts.shape[-1] != 9 or np.any(total <= 0) or np.any(np.asarray(opportunities) <= 0):
        raise ValueError("Expected nonempty nine-symbol counts and adjacent observation pairs.")
    p = counts / total
    logp = np.zeros_like(p, dtype=float)
    np.log(p, out=logp, where=p > 0)
    h = -(p * logp).sum(axis=-1)
    occupied = (counts > 0).sum(axis=-1)
    joint = counts.reshape(*counts.shape[:-1], 3, 3)
    return np.stack((h / np.log(9), np.exp(h), p.max(axis=-1), p[..., 4], occupied,
                     np.asarray(switches) / opportunities, occupied == 1,
                     (joint.sum(axis=-1) > 0).sum(axis=-1) == 1,
                     (joint.sum(axis=-2) > 0).sum(axis=-1) == 1), axis=-1)


def sequence_counts(symbols):
    """Input shape [ROI, time]. Never count transitions between ROIs."""
    s = np.asarray(symbols)
    if s.ndim != 2 or s.shape[1] < 2 or not np.issubdtype(s.dtype, np.integer) or (s < 0).any() or (s > 8).any():
        raise ValueError("Expected integer symbols 0..8, [ROI,time>=2].")
    counts = np.stack([(s == k).sum(axis=-1) for k in range(9)], axis=-1)
    switches = (s[:, 1:] != s[:, :-1]).sum(axis=-1)
    return counts, switches


def select_development(cohort, splits, raw_path, meta_path):
    """Validate frozen cohort identity and indexing without using test observations."""
    verify_digest(raw_path, cohort["timeseries_sha256"])
    verify_digest(meta_path, cohort["metadata_sha256"])
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    expected = tuple(cohort[k] for k in ("n_recordings", "n_rois", "n_timepoints"))
    if raw.shape != expected or str(raw.dtype) != cohort["dtype"]:
        raise ValueError("Array shape/dtype differs from protocol.")
    ids = pd.read_csv(meta_path, usecols=["ID"], dtype={"ID": "string"}).ID.str.strip()
    rows = splits[splits.cohort == cohort["cohort"]].copy()
    if len(rows) != len(ids) or set(rows.array_index) != set(range(len(ids))):
        raise ValueError("Frozen cohort split does not cover every array index exactly once.")
    if not np.array_equal(rows.ID.to_numpy(), ids.iloc[rows.array_index.to_numpy()].to_numpy()):
        raise ValueError("Frozen split IDs differ from original array order.")
    dev = rows[rows.split == "development"].sort_values("array_index")
    held = rows[rows.split == "test"]
    if dev.empty or held.empty or set(dev.group_id) & set(held.group_id):
        raise ValueError("Invalid frozen development/test groups.")
    if not dev.eligible.astype(str).str.lower().eq("true").all():
        raise ValueError("Development split contains ineligible recordings.")
    return raw, dev


def named(values, prefix=""):
    return {prefix + k: float(v) for k, v in zip(METRICS, values)}


def summarize(values, prefix):
    """Each row has equal weight; quantiles are descriptive, not confidence intervals."""
    v = np.asarray(values).reshape(-1, len(METRICS))
    result = named(v.mean(axis=0), prefix + "mean_")
    for q in (0.05, 0.5, 0.95):
        result.update(named(np.quantile(v, q, axis=0), prefix + f"q{int(q*100):02d}_"))
    return result


def frequency_rows(base, counts):
    joint = counts.reshape(3, 3)
    total = int(counts.sum())
    rows = []
    for k, count in enumerate(counts):
        rows.append(dict(base, kind="joint", symbol=k, deviation=k//3-1,
                         momentum=k%3-1, count=int(count), proportion=float(count/total)))
    for kind, marginal in (("deviation", joint.sum(axis=1)), ("momentum", joint.sum(axis=0))):
        for k, count in enumerate(marginal):
            rows.append(dict(base, kind=kind, symbol=k-1,
                             deviation=k-1 if kind=="deviation" else None,
                             momentum=k-1 if kind=="momentum" else None,
                             count=int(count), proportion=float(count/total)))
    return rows


def analyze_cohort(raw, dev, cohort, support, grid, detail=None):
    """Preprocess once per recording; accumulate counts independently per candidate."""
    nr, nt = raw.shape[1], support["common_samples_observed"]
    n = len(dev)
    # Only compact local metric arrays are retained, not signal/encoding grids.
    local = np.empty((len(grid), n, nr, len(METRICS)), dtype=np.float32)
    subjects = np.empty((len(grid), n, len(METRICS)), dtype=np.float64)
    totals = np.zeros((len(grid), 9), dtype=np.int64)
    changes = np.zeros(len(grid), dtype=np.int64)
    subject_rows = []
    name = cohort["cohort"]
    for i, row in enumerate(dev.itertuples(index=False)):
        try:
            a, b = features(raw[row.array_index:row.array_index+1], cohort, support)
        except ValueError as exc:
            raise ValueError(f"{name}, development ID {row.ID}: preprocessing failed; "
                             "revise protocol QC rather than silently exclude this recording.") from exc
        dc = {d: trinarize(a, d) for d in {d for d, _ in grid}}
        mc = {m: trinarize(b, m) for m in {m for _, m in grid}}
        for g, (d, m) in enumerate(grid):
            c, s = sequence_counts(pair_to_fixed_category(dc[d], mc[m]))
            loc = metrics(c, s, nt-1)
            pooled = metrics(c.sum(axis=0), s.sum(), nr*(nt-1))
            local[g, i] = loc
            subjects[g, i] = pooled
            totals[g] += c.sum(axis=0)
            changes[g] += s.sum()
            base = dict(cohort=name, deviation_threshold=d, momentum_threshold=m,
                        ID=str(row.ID), array_index=int(row.array_index), group_id=str(row.group_id))
            subject_rows.append(dict(base, **named(pooled, "pooled_"),
                                     **named(loc.mean(axis=0), "roi_mean_")))
            if detail is not None:
                for j, v in enumerate(loc):
                    detail.writerow([name, d, m, row.ID, row.array_index, row.group_id, j, *v, *c[j]])
        if (i+1) % 50 == 0 or i+1 == n:
            print(f"{name}: {i+1}/{n} development recordings", flush=True)

    summary, frequencies, roi_rows = [], [], []
    for g, (d, m) in enumerate(grid):
        base = dict(cohort=name, deviation_threshold=d, momentum_threshold=m)
        pooled = metrics(totals[g], changes[g], n*nr*(nt-1))
        summary.append(dict(base, n_recordings=n, n_groups=dev.group_id.nunique(), n_rois=nr,
                            n_timepoints=nt, total_observations=int(totals[g].sum()),
                            switching_pairs=n*nr*(nt-1), **named(pooled, "pooled_"),
                            **summarize(subjects[g], "recording_"),
                            **summarize(local[g], "local_"),
                            missing_joint_categories=int((totals[g]==0).sum()),
                            obvious_pooled_collapse=bool(pooled[6])))
        # The named pooled metric fields already include both marginal collapse
        # indicators; cast these to bool without passing duplicate dict keywords.
        summary[-1].update(pooled_deviation_constant=bool(pooled[7]),
                           pooled_momentum_constant=bool(pooled[8]))
        frequencies.extend(frequency_rows(base, totals[g]))
        for j in range(nr):
            roi_rows.append(dict(base, roi_index=j, **summarize(local[g, :, j], "recording_")))
    return summary, frequencies, subject_rows, roi_rows


def plot_heatmaps(summary, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = [("pooled_entropy_normalized", "Pooled entropy"),
              ("pooled_center_fraction", "Central category fraction"),
              ("pooled_effective_symbols", "Effective symbols"),
              ("local_mean_entropy_normalized", "Mean local entropy"),
              ("local_mean_single_symbol", "Single-symbol ROI sequences"),
              ("local_mean_switching_rate", "Observation switching rate")]
    for cohort, df in summary.groupby("cohort"):
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
        for ax, (field, label) in zip(axes.flat, fields):
            pivot = df.pivot(index="momentum_threshold", columns="deviation_threshold", values=field)
            values = pivot.to_numpy()
            vmax = 9 if field == "pooled_effective_symbols" else 1
            im = ax.imshow(values, origin="lower", aspect="auto", vmin=0 if vmax==1 else 1,
                           vmax=vmax, cmap="viridis")
            ax.set(xticks=range(len(pivot.columns)), xticklabels=pivot.columns,
                   yticks=range(len(pivot.index)), yticklabels=pivot.index,
                   xlabel="Deviation threshold", ylabel="Momentum threshold", title=label)
            for i, j in np.ndindex(values.shape):
                ax.text(j, i, f"{values[i,j]:.2f}", ha="center", va="center",
                        color="black" if im.norm(values[i,j]) > .6 else "white")
            fig.colorbar(im, ax=ax, shrink=.8)
        fig.suptitle(f"{cohort} development: descriptive threshold assessment")
        fig.savefig(out / f"threshold_heatmaps_{cohort}.png", dpi=180)
        plt.close(fig)


def run(protocol_dir, output=None, local_details=False):
    protocol_dir = Path(protocol_dir).expanduser().resolve()
    protocol_path = protocol_dir / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["schema_version"] != 1 or protocol["split_status"] != "frozen":
        raise ValueError("Expected Validation 00 schema 1 with frozen split.")
    if protocol["settings"]["sequence_unit"] != "subject_roi":
        raise ValueError("Expected subject-ROI sequence unit.")
    split_path = protocol_dir / "subject_splits.csv"
    verify_digest(split_path, protocol["subject_splits_sha256"])
    splits = pd.read_csv(split_path, dtype={"ID": "string", "group_id": "string"})
    if set(splits.cohort) != {"HCP", "OASIS"} or {c["cohort"] for c in protocol["cohorts"]} != {"HCP", "OASIS"} or len(protocol["cohorts"]) != 2:
        raise ValueError("Expected HCP and OASIS cohorts in protocol and split.")
    grid = grid_values(protocol["settings"])
    support = protocol["temporal_support"]
    out = Path(output or ROOT/"validation_results/02_threshold"/
               datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")).expanduser().resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".threshold-", dir=out.parent) as tmp:
        tmp = Path(tmp)
        summary, frequencies, subjects, rois = [], [], [], []
        # Detailed per-recording-by-ROI rows are opt-in to keep large files off disk by default.
        detail_file = gzip.open(tmp/"subject_roi_quality.csv.gz", "wt", newline="", encoding="utf-8") if local_details else None
        try:
            detail = csv.writer(detail_file) if detail_file else None
            if detail:
                detail.writerow(["cohort", "deviation_threshold", "momentum_threshold", "ID",
                                 "array_index", "group_id", "roi_index", *METRICS,
                                 *[f"count_{i}" for i in range(9)]])
            for cohort in protocol["cohorts"]:
                directory = Path(cohort["directory"])
                raw, dev = select_development(cohort, splits, directory/"timeseries.npy", directory/"metadata.csv")
                results = analyze_cohort(raw, dev, cohort, support, grid, detail)
                for target, rows in zip((summary, frequencies, subjects, rois), results):
                    target.extend(rows)
        finally:
            if detail_file:
                detail_file.close()
        df = pd.DataFrame(summary)
        df.to_csv(tmp/"threshold_grid.csv", index=False)
        pd.DataFrame(frequencies).to_csv(tmp/"symbol_frequencies.csv", index=False)
        pd.DataFrame(subjects).to_csv(tmp/"subject_quality.csv", index=False)
        pd.DataFrame(rois).to_csv(tmp/"roi_quality.csv", index=False)
        plot_heatmaps(df, tmp)
        candidates = []
        for d, m in grid:
            rows = [r for r in summary if r["deviation_threshold"]==d and r["momentum_threshold"]==m]
            flags = [dict(cohort=r["cohort"], pooled_single_symbol=r["obvious_pooled_collapse"],
                          pooled_deviation_constant=r["pooled_deviation_constant"],
                          pooled_momentum_constant=r["pooled_momentum_constant"]) for r in rows]
            candidates.append(dict(deviation_threshold=d, momentum_threshold=m,
                                   cohort_flags=flags, decision="not_assessed"))
        manifest = dict(schema_version=1, mode="descriptive_only", hmm_fits=0,
                        selection_performed=False, protocol_status=protocol["status"],
                        protocol_path=str(protocol_path), protocol_sha256=file_digest(protocol_path),
                        split_sha256=protocol["subject_splits_sha256"],
                        code_sha256=file_digest(Path(__file__)), split="development",
                        temporal_support=support, cohorts=protocol["cohorts"],
                        numpy_version=np.__version__, pandas_version=pd.__version__,
                        local_details=local_details, candidate_count=len(grid),
                        candidate_evaluations=len(summary), candidates=candidates,
                        note="All candidates retained; not a formal adequacy gate or threshold recommendation.")
        (tmp/"threshold_assessment.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        if out.exists():
            raise FileExistsError(out)
        os.rename(tmp, out)
    print(f"Completed {len(summary)} cohort-threshold assessments, 0 HMM fits. Results: {out}", flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol-dir", required=True, type=Path, help="Validation 00 output directory")
    p.add_argument("--output", type=Path, help="New results directory; never overwritten")
    p.add_argument("--local-details", action="store_true", help="Export compressed subject-by-ROI rows")
    args = p.parse_args(argv)
    run(args.protocol_dir, args.output, args.local_details)
