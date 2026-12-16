"""Validation-only synthetic experiments. No real data or production outputs."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import hmmlearn
import numpy as np
import pandas as pd
import scipy
import sklearn
from hmmlearn.hmm import CategoricalHMM
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from threadpoolctl import threadpool_limits

from src.config import load_experiment_config
from src.hmm.model import fit_categorical_hmm, fit_gaussian_hmm
from src.pipeline.preprocessing_pipeline import build_symbolic_representation
from src.symbolic.thresholding import trinarize
from src.symbolic.encoding import pair_to_fixed_category

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ("M1_gaussian_deviation", "M2_gaussian_deviation_momentum")
SCENARIOS = ("gaussian", "autoregressive", "mixed", "null")


def seed_for(seed: int, *parts: int) -> int:
    return int(np.random.SeedSequence([seed, *parts]).generate_state(1)[0])


def generate_signal(scenario, shape, k, stay, seed):
    """Known Markov switches, independent subject-ROI sequences, or stationary null.

    In the AR-only generator all states have the same theoretical mean and
    unit stationary marginal variance; they differ in autocorrelation.
    At transitions that stationarity is only an approximation.
    """
    if scenario not in SCENARIOS or k < 2 or not 0 < stay < 1:
        raise ValueError("Invalid generator parameters.")
    rng = np.random.default_rng(seed)
    n, r, t = shape
    truth = None
    if scenario != "null":
        truth = np.empty(shape, dtype=np.int32)
        truth[..., 0] = rng.integers(k, size=(n, r))
        for i in range(1, t):
            previous = truth[..., i-1]
            switch = rng.random((n, r)) >= stay
            offset = rng.integers(1, k, size=(n, r))
            truth[..., i] = np.where(switch, (previous + offset) % k, previous)
    if scenario == "gaussian":
        means = np.linspace(-1.5, 1.5, k)
        signal = means[truth] + 0.5 * rng.normal(size=shape)
    else:
        signal = np.empty(shape, dtype=float)
        if scenario == "null":
            mu = np.zeros(shape)
            phi = np.full(shape, 0.7)
            sigma = np.ones(shape)
        elif scenario == "autoregressive":
            mu = np.zeros(shape)
            phi = np.linspace(0.05, 0.9, k)[truth]
            sigma = np.ones(shape)
        else:
            mu = np.linspace(-1.2, 1.2, k)[truth]
            phi = np.linspace(0.15, 0.85, k)[truth]
            sigma = np.linspace(0.6, 1.0, k)[truth]
        signal[..., 0] = mu[..., 0] + sigma[..., 0] * rng.normal(size=(n, r))
        for i in range(1, t):
            p = phi[..., i]
            m = mu[..., i]
            signal[..., i] = m + p * (signal[..., i-1] - m) + (
                sigma[..., i] * np.sqrt(1 - p*p) * rng.normal(size=(n, r))
            )
    return signal, truth


def add_noise(clean, standard_noise, snr_db):
    """Scale the same independent additive noise realization per ROI to target SNR."""
    if np.isposinf(snr_db):
        return clean.copy()
    signal_power = np.var(clean, axis=-1, keepdims=True)
    noise = standard_noise - standard_noise.mean(axis=-1, keepdims=True)
    noise_power = np.mean(noise**2, axis=-1, keepdims=True)
    return clean + noise * np.sqrt(signal_power / (noise_power * 10**(snr_db/10)))


def prepare(data, cfg, use_smoothing):
    """Reuse the existing preprocessing exactly once; no resampling in this pilot."""
    p = cfg.preprocess
    return build_symbolic_representation(
        data=data, standardize_method=p.standardize_method,
        smooth=bool(use_smoothing and p.smooth), smooth_window=p.smooth_window,
        center_diff_on_diff_series=p.center_diff_on_diff_series,
        fill_first_diff=p.fill_first_diff, deviation_threshold=1.,
        momentum_threshold=1., downsample=False,
        source_tr_seconds=p.source_tr_seconds,
        target_tr_seconds=p.source_tr_seconds,
    )


def aligned_truth(truth, prep, fill):
    if truth is None:
        return None
    result = truth[..., 1:] if fill == "drop" else truth
    if result.shape != prep["x_std"].shape:
        raise ValueError("Ground truth does not align with observation support.")
    return result


def interior_mask(truth, radius):
    """Exclude points within radius of a switch (secondary ARI only)."""
    mask = np.ones(truth.shape, dtype=bool)
    switch = np.zeros(truth.shape, dtype=bool)
    switch[..., 1:] = truth[..., 1:] != truth[..., :-1]
    t = truth.shape[-1]
    for shift in range(-radius, radius+1):
        if abs(shift) >= t:
            continue
        if shift >= 0:
            mask[..., shift:] &= ~switch[..., :t-shift]
        else:
            mask[..., :t+shift] &= ~switch[..., -shift:]
    return mask


def observations(x, dx, family, deviation=None, momentum=None):
    if family == BASELINES[0]:
        return x.reshape(-1, 1)
    if family == BASELINES[1]:
        return np.stack((x, dx), axis=-1).reshape(-1, 2)
    a = trinarize(x, deviation)
    if family == "M3_categorical_deviation":
        return (a + 1).astype(np.int64).reshape(-1, 1)
    b = trinarize(dx, momentum)
    return pair_to_fixed_category(a, b).astype(np.int64).reshape(-1, 1)


def model_specs(deviation_grid, momentum_grid):
    for family in BASELINES:
        yield family, None, None
    for d in deviation_grid:
        yield "M3_categorical_deviation", d, None
    for d, m in itertools.product(deviation_grid, momentum_grid):
        yield "M4_momentum", d, m


def fit_and_predict(train, test, train_lengths, test_lengths, family, k, args, cfg, fit_seeds):
    """Choose best finite fit on training likelihood only, same budget per model."""
    best = None
    errors, start_records = [], []
    for seed in fit_seeds:
        try:
            kw = dict(n_hidden_states=k, n_iter=args.n_iter, tol=args.tol,
                      random_state=seed, verbose=False)
            if family in BASELINES:
                model = fit_gaussian_hmm(train, train_lengths, **kw,
                    covariance_type=cfg.gaussian_hmm.covariance_type,
                    min_covar=cfg.gaussian_hmm.min_covar)
            elif family == "M4_momentum":
                model = fit_categorical_hmm(train, train_lengths, **kw)
            else:
                # Validation-only M3: the production categorical fitter has 9 symbols.
                model = CategoricalHMM(n_components=k, n_features=3,
                    n_iter=args.n_iter, tol=args.tol, random_state=seed,
                    init_params="ste", params="ste")
                model.fit(train, lengths=train_lengths)
            score = float(model.score(train, lengths=train_lengths))
            history = np.asarray(model.monitor_.history, dtype=float)
            if not np.isfinite(score) or not np.isfinite(history).all():
                raise ValueError("Nonfinite training likelihood.")
            delta = float(history[-1] - history[-2]) if len(history) >= 2 else None
            converged = delta is not None and -1e-6 <= delta < args.tol
            start_records.append(dict(fit_seed=seed, status="ok", train_log_likelihood=score,
                converged=bool(converged), iterations=int(model.monitor_.iter), last_delta=delta))
            if best is None or score > best[0]:
                best = (score, model, seed, converged)
        except Exception as exc:
            errors.append(f"{seed}: {type(exc).__name__}: {exc}")
            start_records.append(dict(fit_seed=seed, status="failed", error=errors[-1]))
    if best is None:
        return None, dict(status="failed", failed_starts=len(errors), successful_starts=0,
                          error=" | ".join(errors)), start_records
    score, model, seed, converged = best
    try:
        # predict uses Viterbi with the model's default decoder. No test refitting.
        pred = model.predict(test, lengths=test_lengths)
        if len(pred) != len(test) or np.any((pred < 0) | (pred >= k)):
            raise ValueError("Invalid decoded states.")
        return pred, dict(status="ok", selected_fit_seed=seed, converged=converged,
                          train_log_likelihood=score, failed_starts=len(errors),
                          successful_starts=len(fit_seeds)-len(errors),
                          error=" | ".join(errors)), start_records
    except Exception as exc:
        return None, dict(status="failed", failed_starts=len(errors),
                          successful_starts=len(fit_seeds)-len(errors),
                          error=f"Test decoding: {type(exc).__name__}: {exc}"), start_records


def state_stats(labels, k, tr):
    """Pooled FO, dwell (seconds), visits and observed transitions, no ROI joins."""
    a = labels.reshape(-1, labels.shape[-1])
    counts = np.bincount(a.ravel(), minlength=k)
    pairs = a[:, :-1] * k + a[:, 1:]
    transitions = np.bincount(pairs.ravel(), minlength=k*k).reshape(k, k)
    row_totals = transitions.sum(axis=1, keepdims=True)
    trans = np.divide(transitions, row_totals, out=np.full((k,k), np.nan),
                      where=row_totals > 0)
    # Each ROI start is one visit; only internal state changes are new visits.
    starts = np.bincount(a[:, 0], minlength=k)
    visits = starts + np.bincount(a[:, 1:][a[:, 1:] != a[:, :-1]], minlength=k)
    dwell = np.divide(counts * tr, visits, out=np.full(k, np.nan), where=visits>0)
    return counts / counts.sum(), dwell, visits, trans


def metrics(truth, pred, k, tr, mask, min_fo):
    fo, _, _, _ = state_stats(pred, k, tr)
    result = dict(valid_states=int((fo >= min_fo).sum()), min_state_fo=float(fo.min()),
                  max_state_fo=float(fo.max()), switching_rate=float(
                      np.mean(pred[...,1:] != pred[...,:-1])),
                  fo_entropy=float(-np.sum(fo[fo>0]*np.log(fo[fo>0]))/np.log(k)))
    if truth is None:
        return result
    y, h = truth.ravel(), pred.ravel()
    result.update(ari=float(adjusted_rand_score(y,h)),
                  ami=float(adjusted_mutual_info_score(y,h)))
    result["interior_fraction"] = float(mask.mean())
    result["ari_interior"] = (float(adjusted_rand_score(truth[mask],pred[mask]))
                              if mask.sum() > 1 and np.unique(truth[mask]).size > 1 else np.nan)
    contingency = np.bincount(y*k+h, minlength=k*k).reshape(k,k)
    a, b = linear_sum_assignment(-contingency)
    mapping = np.empty(k, dtype=int)
    mapping[b] = a
    aligned = mapping[pred]
    f_true, d_true, v_true, p_true = state_stats(truth, k, tr)
    f_pred, d_pred, v_pred, p_pred = state_stats(aligned, k, tr)
    # Undefined error is not turned into a successful zero error.
    dwell_valid = np.isfinite(d_true) & np.isfinite(d_pred)
    trans_valid = np.isfinite(p_true).all(axis=1) & np.isfinite(p_pred).all(axis=1)
    result.update(fo_mae=float(np.mean(abs(f_true-f_pred))),
                  mdt_mae_seconds=float(np.mean(abs(d_true[dwell_valid]-d_pred[dwell_valid])))
                  if dwell_valid.any() else np.nan,
                  mdt_states_compared=int(dwell_valid.sum()),
                  visit_mae=float(np.mean(abs(v_true-v_pred))),
                  transition_mae=float(np.mean(abs(p_true[trans_valid]-p_pred[trans_valid])))
                  if trans_valid.any() else np.nan,
                  transition_rows_compared=int(trans_valid.sum()))
    return result


def paired_gate(frame, args):
    """Per scenario/noise paired contrasts on independent simulation replicates.

    A candidate must clear both Gaussian controls in every tested positive
    condition. An unset margin yields descriptive comparisons only.
    Percentile replicate bootstrap intervals are exploratory, not confirmatory.
    """
    rows = []
    rng = np.random.default_rng(seed_for(args.seed, 951))
    if frame.empty:
        return pd.DataFrame()
    for (scenario, snr), group in frame.groupby(["scenario","snr_db"], sort=True):
        for (d,m), cand in group[group.family=="M4_momentum"].groupby(
                ["deviation_threshold","momentum_threshold"]):
            for baseline in BASELINES:
                base = group[group.family==baseline]
                pair = cand.merge(base, on="replicate", suffixes=("_m","_g"), how="outer")
                valid = (pair.status_m.eq("ok") & pair.status_g.eq("ok")
                         & pair.ari_m.notna() & pair.ari_g.notna())
                delta = (pair.loc[valid,"ari_m"] - pair.loc[valid,"ari_g"]).to_numpy()
                lo = hi = np.nan
                if len(delta) >= 2:
                    boot = rng.choice(delta, (args.bootstrap, len(delta)), replace=True).mean(axis=1)
                    lo,hi = np.quantile(boot,[.025,.975])
                adequate = (len(delta)==args.repetitions and len(delta)>=2
                    and pair.loc[valid,"valid_states_m"].ge(args.k).all()
                    and pair.loc[valid,"valid_states_g"].ge(args.k).all()
                    and pair.loc[valid,"converged_m"].eq(True).all()
                    and pair.loc[valid,"converged_g"].eq(True).all())
                status = ("margin_not_set" if args.noninferiority_margin is None else
                          "pilot_only" if args.quick else
                          "insufficient_or_invalid" if not adequate else
                          "pass" if lo >= -args.noninferiority_margin else "not_established")
                rows.append(dict(scenario=scenario,snr_db=snr,deviation_threshold=d,
                    momentum_threshold=m,baseline=baseline,paired_replicates=len(delta),
                    expected_replicates=args.repetitions,mean_ari_difference=float(delta.mean())
                    if len(delta) else np.nan,ci_low=lo,ci_high=hi,
                    margin=args.noninferiority_margin,comparison_status=status))
    result = pd.DataFrame(rows)
    if not result.empty:
        result["candidate_status"] = result.groupby(
            ["deviation_threshold","momentum_threshold"])["comparison_status"].transform(
                lambda s: "pass_all_conditions" if s.eq("pass").all() else
                "margin_not_set" if args.noninferiority_margin is None else "not_established")
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT/"src/configs/experiment_config.json")
    p.add_argument("--output", type=Path, default=None, help="New run directory (must not exist)")
    p.add_argument("--quick", action="store_true", help="Tiny smoke test, not scientific evidence")
    p.add_argument("--subjects", type=int, default=50)
    p.add_argument("--rois", type=int, default=10)
    p.add_argument("--timepoints", type=int, default=300)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--stay", type=float, default=.9)
    p.add_argument("--repetitions", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--test-fraction", type=float, default=.3)
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=["gaussian","autoregressive","mixed","null"])
    p.add_argument("--snr-db", nargs="+", type=float, default=[float("inf"),20.,10.,0.])
    p.add_argument("--deviation-grid", nargs="+", type=float)
    p.add_argument("--momentum-grid", nargs="+", type=float)
    p.add_argument("--starts", type=int, default=1)
    p.add_argument("--n-iter", type=int)
    p.add_argument("--tol", type=float)
    p.add_argument("--use-config-smoothing", action="store_true")
    p.add_argument("--save-data", action="store_true")
    p.add_argument("--noninferiority-margin", type=float, default=None, help="Predeclared acceptable absolute ARI loss; omitted means no gate")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args(argv)
    if args.quick:
        args.subjects, args.rois, args.timepoints = 8, 2, 64
        args.repetitions, args.starts, args.n_iter = 2, 1, 20
        args.scenarios, args.snr_db = ["gaussian","autoregressive","null"], [float("inf"),10.]
        args.deviation_grid, args.momentum_grid = [0.9],[0.9]
    if (args.subjects < 4 or args.rois < 1 or args.timepoints < 8 or args.k < 2
        or args.repetitions < 1 or args.starts < 1 or args.seed < 0
        or not 0 < args.stay < 1 or not 0 < args.test_fraction < 1
        or args.bootstrap < 100 or args.threads < 1
        or not all(np.isfinite(s) or np.isposinf(s) for s in args.snr_db)
        or args.noninferiority_margin is not None and not 0 <= args.noninferiority_margin <= 1):
        p.error("Invalid dimensions, probabilities, seeds, SNR, repetitions or margin.")
    if len(set(args.scenarios)) != len(args.scenarios) or len(set(args.snr_db)) != len(args.snr_db):
        p.error("Duplicate scenarios or SNR conditions are not allowed.")
    return args


def run(args):
    cfg = load_experiment_config(args.config)
    args.n_iter = cfg.hmm.n_iter if args.n_iter is None else args.n_iter
    args.tol = cfg.hmm.tol if args.tol is None else args.tol
    dg = args.deviation_grid or cfg.symbolic.deviation_thresholds
    mg = args.momentum_grid or cfg.symbolic.momentum_thresholds
    if (not dg or not mg or any(not np.isfinite(v) or v<0 for v in dg+mg)
        or len(set(dg))!=len(dg) or len(set(mg))!=len(mg) or args.n_iter<1
        or not np.isfinite(args.tol) or args.tol<=0):
        raise ValueError("Invalid candidate grid or fit settings.")
    args.deviation_grid,args.momentum_grid = dg,mg
    out = args.output or ROOT/"validation_results/06_simulation"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out.mkdir(parents=True, exist_ok=False)
    try:
        git = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True,
                                      stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        git = None
    metadata = dict(args={**vars(args), "snr_db": ["inf" if np.isposinf(v) else v for v in args.snr_db]},
                    preprocessing=asdict(cfg.preprocess),
                    downsample_applied=False, smoothing_applied=bool(args.use_config_smoothing and cfg.preprocess.smooth),
                    gaussian_config=asdict(cfg.gaussian_hmm), min_state_fo=cfg.score.min_state_fo,
                    config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    git_commit=git, python=platform.python_version(), numpy=np.__version__,
                    sklearn=sklearn.__version__, scipy=scipy.__version__, hmmlearn=hmmlearn.__version__,
                    status="running", evidence="pilot" if args.quick else "development")
    def write_metadata():
        # JSON standards do not allow Infinity; record clean SNR as a string.
        (out/"run_manifest.json").write_text(json.dumps(metadata,indent=2,default=str,allow_nan=False))
    write_metadata()
    manifest, recovery, nulls, starts = [], [], [], []
    def flush():
        pd.DataFrame(manifest).to_csv(out/"simulation_manifest.csv",index=False)
        pd.DataFrame(recovery).to_csv(out/"recovery_metrics.csv",index=False)
        pd.DataFrame(nulls).to_csv(out/"null_process_metrics.csv",index=False)
        pd.DataFrame(starts).to_csv(out/"fit_starts.csv",index=False)
    try:
        with threadpool_limits(limits=args.threads):
            for scenario in args.scenarios:
                sid = SCENARIOS.index(scenario)
                for rep in range(args.repetitions):
                    data_seed = seed_for(args.seed, sid, rep, 1)
                    noise_seed = seed_for(args.seed, sid, rep, 2)
                    split_seed = seed_for(args.seed, sid, rep, 3)
                    shape=(args.subjects,args.rois,args.timepoints)
                    clean, truth = generate_signal(scenario,shape,args.k,args.stay,data_seed)
                    noise = np.random.default_rng(noise_seed).normal(size=shape)
                    ids = np.random.default_rng(split_seed).permutation(args.subjects)
                    ntest = min(args.subjects-2,max(2,round(args.subjects*args.test_fraction)))
                    test_idx,train_idx = np.sort(ids[:ntest]),np.sort(ids[ntest:])
                    fit_seeds=[seed_for(args.seed,sid,rep,4,i) for i in range(args.starts)]
                    for snr in args.snr_db:
                        snr_label="clean" if np.isposinf(snr) else str(float(snr))
                        data=add_noise(clean,noise,snr)
                        prep=prepare(data,cfg,args.use_config_smoothing)
                        y=aligned_truth(truth,prep,cfg.preprocess.fill_first_diff)
                        x,dx=prep["x_std"],prep["dx_std"]
                        t=x.shape[-1]
                        ytest=y[test_idx] if y is not None else None
                        radius=1+(cfg.preprocess.smooth_window//2 if metadata["smoothing_applied"] else 0)
                        mask=interior_mask(ytest,radius) if ytest is not None else None
                        common=dict(scenario=scenario,replicate=rep,snr_db=snr_label,
                                    data_seed=data_seed,noise_seed=noise_seed,split_seed=split_seed,
                                    n_train_subjects=len(train_idx),n_test_subjects=len(test_idx),
                                    observed_timepoints=t,k=args.k)
                        file_name=""
                        if args.save_data:
                            folder=out/"data"/f"{scenario}_rep{rep}_{snr_label}"
                            folder.mkdir(parents=True)
                            np.save(folder/"synthetic_timeseries.npy",data)
                            if truth is not None:
                                np.save(folder/"ground_truth_states.npy",truth)
                            file_name=str(folder.relative_to(out))
                        manifest.append(dict(**common,train_subject_ids=json.dumps(train_idx.tolist()),
                            test_subject_ids=json.dumps(test_idx.tolist()),fit_seeds=json.dumps(fit_seeds),
                            data_dir=file_name,truth_available=truth is not None))
                        train_lengths=np.full(len(train_idx)*args.rois,t,dtype=int)
                        test_lengths=np.full(len(test_idx)*args.rois,t,dtype=int)
                        print(f"{scenario} replicate {rep+1}/{args.repetitions} SNR={snr_label}",flush=True)
                        for family,d,m in model_specs(dg,mg):
                            row=dict(**common,family=family,deviation_threshold=d,momentum_threshold=m)
                            train=observations(x[train_idx],dx[train_idx],family,d,m)
                            test=observations(x[test_idx],dx[test_idx],family,d,m)
                            pred,fit,records=fit_and_predict(train,test,train_lengths,test_lengths,
                                                           family,args.k,args,cfg,fit_seeds)
                            starts.extend(dict(**row,**record) for record in records)
                            row.update(fit)
                            if pred is not None:
                                row.update(metrics(ytest,pred.reshape(len(test_idx),args.rois,t),
                                    args.k,cfg.preprocess.source_tr_seconds,mask,cfg.score.min_state_fo))
                            (recovery if ytest is not None else nulls).append(row)
                        flush()
        frame=pd.DataFrame(recovery)
        if not frame.empty:
            # Keep all expected columns even if every fit failed.
            for c in ["ari","valid_states","converged"]:
                if c not in frame:
                    frame[c]=np.nan
        gate=paired_gate(frame,args)
        gate.to_csv(out/"validity_gate.csv",index=False)
        if not gate.empty:
            gate[["deviation_threshold","momentum_threshold","candidate_status"]].drop_duplicates().to_csv(
                out/"candidate_gate_summary.csv",index=False)
        if not frame.empty and frame.status.eq("ok").any():
            ok=frame[frame.status=="ok"]
            cols=[v for v in ["ari","ami","ari_interior","fo_mae","mdt_mae_seconds","visit_mae",
                              "transition_mae","valid_states"] if v in ok]
            groups=["scenario","snr_db","family","deviation_threshold","momentum_threshold"]
            summary=ok.groupby(groups,dropna=False)[cols].agg(["mean","std","count"])
            summary.columns=["_".join(v) for v in summary.columns]
            summary.reset_index().to_csv(out/"recovery_summary.csv",index=False)
        metadata["failed_model_runs"]=sum(r["status"]=="failed" for r in recovery+nulls)
        metadata["status"]="completed_with_fit_failures" if metadata["failed_model_runs"] else "completed"
    except BaseException:
        metadata["status"]="interrupted_or_failed"
        raise
    finally:
        flush()
        write_metadata()
    print(f"Results: {out}",flush=True)
    return out


def main(argv=None):
    run(parse_args(argv))
