"""Low-memory dataset QC and protocol preparation. No HMM fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import tempfile
import zipfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_experiment_config
from src.utils.provenance import file_digest

ROOT = Path(__file__).resolve().parents[2]
FILES = ("timeseries.npy", "metadata.csv", "dataset.npz")
MISSING_GENDER = {"", "nan", "none", "<na>", "unknown", "missing", "n/a", "na", "not available"}


def digest_stream(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def read_cohort(directory, name, age_unit, group_column, assume_independent,
                expected_rois, tr, age_min=None, age_max=None):
    """Validate converter output without loading the complete time-series array.

    The converter produces a byte-identical .npy member in dataset.npz.
    Checking its streaming SHA256 authenticates the link between metadata IDs
    and the external .npy file without expanding the full array into RAM.
    """
    directory = Path(directory).expanduser().resolve()
    paths = {f: directory / f for f in FILES}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    raw = np.load(paths["timeseries.npy"], mmap_mode="r", allow_pickle=False)
    if (raw.ndim != 3 or raw.shape[1] != expected_rois or
            raw.shape[0] < 4 or raw.shape[-1] < 3 or
            not (np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.floating))):
        raise ValueError(f"{name}: expected numeric [subjects,{expected_rois},time], "
                         f"at least 4 subjects and 3 timepoints; got {raw.shape}, {raw.dtype}")
    # Strings preserve leading-zero identifiers and group IDs.
    dtypes = {"ID": "string", "Gender": "string", "Gender_raw": "string"}
    if group_column:
        dtypes[group_column] = "string"
    df = pd.read_csv(paths["metadata.csv"], dtype=dtypes)
    if not {"ID","Age","Gender"} <= set(df.columns) or len(df) != raw.shape[0]:
        raise ValueError(f"{name}: missing ID/Age/Gender or metadata row count mismatch.")
    ids = df.ID.str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{name}: missing or duplicate recording ID.")
    age = pd.to_numeric(df.Age, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(age).all():
        raise ValueError(f"{name}: age contains nonfinite values.")
    gender = df.Gender.str.strip()
    gender = gender.mask(gender.str.lower().isin(MISSING_GENDER))
    if group_column:
        if group_column not in df:
            raise ValueError(f"{name}: group column not found: {group_column}")
        groups = df[group_column].astype("string").str.strip()
        if groups.isna().any() or groups.eq("").any():
            raise ValueError(f"{name}: missing participant/family group ID.")
    elif assume_independent:
        groups = ids
    else:
        raise ValueError(f"{name}: supply a participant/family grouping column or explicitly "
                         "confirm one independent participant per ID.")
    # The converter stores object arrays for ID/Gender; only open trusted local bundles.
    with np.load(paths["dataset.npz"], allow_pickle=True) as bundle:
        if not {"id","age","timeseries"} <= set(bundle.files):
            raise ValueError(f"{name}: dataset.npz missing id, age or timeseries.")
        if "gender" not in bundle.files and "gender_raw" not in bundle.files:
            raise ValueError(f"{name}: dataset.npz missing gender or gender_raw.")
        if not np.array_equal(ids.astype(str).to_numpy(), np.asarray(bundle["id"]).astype(str)):
            raise ValueError(f"{name}: metadata IDs/order disagree with dataset.npz.")
        bundled_age = np.asarray(bundle["age"], dtype=float)
        if bundled_age.shape != age.shape or not np.allclose(age, bundled_age, rtol=1e-12, atol=1e-10):
            raise ValueError(f"{name}: ages disagree with dataset.npz.")
        # Compare like-for-like fields. The OASIS converter stores the raw
        # labels and numeric codes separately; do not infer a code-to-sex mapping.
        def normalize(values):
            return values.astype("string").fillna("").str.strip().str.lower().map(
                lambda v: "" if v in MISSING_GENDER else v)

        if "gender" in bundle.files:
            gender_key, csv_gender_key = "gender", "Gender"
        else:
            gender_key, csv_gender_key = "gender_raw", "Gender_raw"
            if csv_gender_key not in df:
                raise ValueError(f"{name}: dataset.npz gender_raw requires metadata.csv Gender_raw.")
        bundled_gender = np.asarray(bundle[gender_key])
        if bundled_gender.shape != (len(df),) or not np.array_equal(
                normalize(df[csv_gender_key]).to_numpy(),
                normalize(pd.Series(bundled_gender.astype(str))).to_numpy()):
            raise ValueError(f"{name}: {csv_gender_key} metadata disagree with dataset.npz {gender_key}.")
        gender_verified_fields = [gender_key]
        if gender_key == "gender_raw":
            has_code = "gender_code" in bundle.files
            if has_code != ("Gender_code" in df):
                raise ValueError(f"{name}: gender_code must have a matching Gender_code column.")
            if has_code:
                csv_code = pd.to_numeric(df.Gender_code, errors="raise").to_numpy(dtype=float)
                npz_code = np.asarray(bundle["gender_code"], dtype=float)
                if (npz_code.shape != csv_code.shape or np.isinf(csv_code).any()
                        or np.isinf(npz_code).any()
                        or not np.array_equal(csv_code, npz_code, equal_nan=True)):
                    raise ValueError(f"{name}: Gender_code metadata disagree with dataset.npz gender_code.")
                gender_verified_fields.append("gender_code")
    digest = file_digest(paths["timeseries.npy"])
    with zipfile.ZipFile(paths["dataset.npz"]) as bundle:
        with bundle.open("timeseries.npy") as member:
            member_digest = digest_stream(member)
    if member_digest != digest:
        raise ValueError(f"{name}: bundled time-series is not byte-identical to timeseries.npy. "
                         "Regenerate the converter outputs together; do not assume row alignment.")
    ages = age / 12.0 if age_unit == "months" else age
    if np.any((ages < 0) | (ages > 130)):
        raise ValueError(f"{name}: implausible age in years; check --{name.lower()}-age-unit.")
    records = []
    for i in range(len(df)):
        x = raw[i]
        finite = np.isfinite(x).all(axis=-1)
        n_nonfinite = int((~finite).sum())
        n_constant = int((np.std(x[finite], axis=-1, dtype=np.float64) <= 1e-12).sum())
        reasons = []
        if n_nonfinite:
            reasons.append("nonfinite_roi")
        if n_constant:
            reasons.append("constant_roi")
        if (age_min is not None and ages[i] < age_min) or (age_max is not None and ages[i] > age_max):
            reasons.append("outside_prespecified_age_range")
        records.append(dict(cohort=name, array_index=i, ID=str(ids.iloc[i]),
                    group_id=str(groups.iloc[i]), age_years=float(ages[i]),
                    gender=None if pd.isna(gender.iloc[i]) else str(gender.iloc[i]),
                    nonfinite_rois=n_nonfinite, constant_rois=n_constant,
                    eligible=not reasons, exclusion_reason=";".join(reasons)))
    qc = pd.DataFrame(records)
    dataset = dict(cohort=name, directory=str(directory), n_recordings=int(raw.shape[0]),
        n_rois=int(raw.shape[1]), n_timepoints=int(raw.shape[2]), dtype=str(raw.dtype),
        source_tr_seconds=float(tr), duration_seconds=float(raw.shape[-1]*tr),
        age_input_unit=age_unit, group_column=group_column or "ID",
        independent_ids_assumed=not bool(group_column), bundle_order_verified=True,
        gender_verified_fields=gender_verified_fields, gender_summary_column="Gender",
        missing_gender_recordings=int(gender.isna().sum()),
        eligible_recordings=int(qc.eligible.sum()), excluded_recordings=int((~qc.eligible).sum()),
        eligible_groups=int(qc.loc[qc.eligible,"group_id"].nunique()),
        raw_age_min_years=float(ages.min()), raw_age_max_years=float(ages.max()),
        timeseries_sha256=digest, metadata_sha256=file_digest(paths["metadata.csv"]),
        dataset_npz_sha256=file_digest(paths["dataset.npz"]))
    return qc, dataset


def split_groups(qc, test_fraction, seed, age_bin_years):
    """Deterministic group-level allocation stratified by median group age.

    Largest-remainder allocation across bins preserves the total number of
    reserved groups. Group size may differ, so recording counts need not be
    exactly 70/30; the realized balance is exported.
    """
    eligible = qc.loc[qc.eligible].copy()
    g = eligible.groupby("group_id", sort=True).age_years.median()
    if len(g) < 4:
        raise ValueError(f"{qc.cohort.iloc[0]}: fewer than four eligible independent groups.")
    rng = np.random.default_rng(seed)
    bins = np.floor(g / age_bin_years).astype(int)
    strata = {int(b): sorted(bins.index[bins == b].tolist()) for b in sorted(bins.unique())}
    ntest = min(len(g)-2, max(2, round(test_fraction*len(g))))
    exact = {b: len(v)*ntest/len(g) for b,v in strata.items()}
    allocated = {b: int(math.floor(v)) for b,v in exact.items()}
    # Random tie breaks are deterministic and avoid privileging age-bin order.
    order = sorted(strata, key=lambda b: (-(exact[b]-allocated[b]), rng.random()))
    for b in order[:ntest-sum(allocated.values())]:
        allocated[b] += 1
    test = set()
    for b, keys in strata.items():
        perm = rng.permutation(keys)
        test.update(perm[:allocated[b]].tolist())
    out = qc.copy()
    # If a group has an excluded recording, all eligible recordings still stay
    # together; the excluded recording remains excluded.
    out["split"] = np.where(~out.eligible,"excluded",
                           np.where(out.group_id.isin(test),"test","development"))
    dev = set(out.loc[out.split=="development","group_id"])
    held = set(out.loc[out.split=="test","group_id"])
    if dev & held or len(dev)<2 or len(held)<2:
        raise RuntimeError("Invalid grouped split.")
    return out


def balance_table(qc):
    records = []
    for (cohort, split), sub in qc.groupby(["cohort","split"],sort=True):
        records.append(dict(cohort=cohort,split=split,n_recordings=len(sub),
            n_groups=sub.group_id.nunique(),age_min_years=float(sub.age_years.min()),
            age_max_years=float(sub.age_years.max()),age_mean_years=float(sub.age_years.mean()),
            age_sd_years=float(sub.age_years.std()) if len(sub)>1 else None,
            gender_counts=json.dumps(sub.gender.fillna("missing").value_counts().to_dict(),sort_keys=True)))
    return pd.DataFrame(records)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hcp-dir", type=Path, required=True)
    p.add_argument("--oasis-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT/"src/configs/experiment_config.json")
    p.add_argument("--output", type=Path, help="New protocol directory; never overwritten")
    p.add_argument("--hcp-age-unit", choices=["years","months"], required=True)
    p.add_argument("--oasis-age-unit", choices=["years","months"], required=True)
    p.add_argument("--hcp-group-column", help="Participant/family grouping column in metadata.csv")
    p.add_argument("--oasis-group-column", help="Participant/family grouping column in metadata.csv")
    p.add_argument("--assume-independent-ids",action="store_true",
                   help="Explicitly confirm unique IDs represent independent participants for cohorts without grouping columns")
    p.add_argument("--hcp-tr",type=float,default=.8)
    p.add_argument("--oasis-tr",type=float,default=2.2)
    p.add_argument("--target-tr",type=float,default=2.2)
    p.add_argument("--expected-rois",type=int,default=278)
    p.add_argument("--roi-order-file",type=Path,help="Common ROI mapping file, fingerprinted if supplied")
    p.add_argument("--confirm-roi-order",action="store_true",
                   help="Confirm both arrays have the same atlas and ROI order (not verifiable from numeric arrays)")
    p.add_argument("--age-min",type=float)
    p.add_argument("--age-max",type=float)
    p.add_argument("--age-bin-years",type=float,default=10)
    p.add_argument("--test-fraction",type=float,default=.3)
    p.add_argument("--seed",type=int,default=188)
    p.add_argument("--primary-k",type=int,default=7)
    p.add_argument("--starts",type=int,default=3)
    p.add_argument("--seed-repeats",type=int,default=10)
    p.add_argument("--split-repeats",type=int,default=10)
    p.add_argument("--bootstrap",type=int,default=2000)
    p.add_argument("--simulation-policy",choices=["deferred","required","omitted"],default="deferred")
    p.add_argument("--simulation-ari-margin",type=float)
    p.add_argument("--reliability-margin",type=float)
    p.add_argument("--min-matched-similarity",type=float)
    p.add_argument("--min-match-coverage",type=float)
    p.add_argument("--min-specificity",type=float)
    p.add_argument("--confirm-criteria",action="store_true",
                   help="Confirm proposed metric/decision rules and thresholds before seeing new results")
    a = p.parse_args(argv)
    if (not all(np.isfinite(v) and v>0 for v in
            (a.hcp_tr,a.oasis_tr,a.target_tr,a.age_bin_years))
            or not 0<a.test_fraction<1 or a.seed<0 or a.expected_rois<1 or a.primary_k<2
            or min(a.starts,a.seed_repeats,a.split_repeats)<1 or a.bootstrap<100):
        p.error("Invalid sampling, split, or experiment parameters.")
    if any(v is not None and (not np.isfinite(v) or not 0<=v<=1) for v in
           (a.simulation_ari_margin,a.reliability_margin,a.min_matched_similarity,a.min_match_coverage,a.min_specificity)):
        p.error("Margins and similarity/coverage thresholds must be between 0 and 1.")
    if any(v is not None and (not np.isfinite(v) or not 0<=v<=130) for v in (a.age_min,a.age_max)):
        p.error("Age bounds must be in years in [0,130].")
    if a.age_min is not None and a.age_max is not None and a.age_min>a.age_max:
        p.error("age-min must not exceed age-max.")
    if not a.assume_independent_ids and (not a.hcp_group_column or not a.oasis_group_column):
        p.error("Provide grouping columns for both cohorts or explicitly confirm independent IDs for missing groups.")
    if a.hcp_dir.expanduser().resolve()==a.oasis_dir.expanduser().resolve():
        p.error("HCP-A and OASIS3 must be different dataset directories.")
    return a


def run(args):
    cfg = load_experiment_config(args.config)
    out = (args.output or ROOT/"validation_results/00_protocol"/
           datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")).expanduser().resolve()
    if out.exists():
        raise FileExistsError(out)
    if args.primary_k not in cfg.hmm.n_hidden_states_values:
        raise ValueError("Primary K must belong to the configured model-order grid.")
    if any(not g or len(set(g))!=len(g) or any(not np.isfinite(v) or v<0 for v in g)
           for g in (cfg.symbolic.deviation_thresholds,cfg.symbolic.momentum_thresholds)):
        raise ValueError("Invalid threshold grid in experiment config.")
    cohorts = []
    ds = []
    for i,(name,dir_,unit,group,tr) in enumerate([
        ("HCP",args.hcp_dir,args.hcp_age_unit,args.hcp_group_column,args.hcp_tr),
        ("OASIS",args.oasis_dir,args.oasis_age_unit,args.oasis_group_column,args.oasis_tr)]):
        print(f"Checking {name}: shapes, metadata, input hashes and subject QC",flush=True)
        qc, info = read_cohort(dir_,name,unit,group,args.assume_independent_ids,
                               args.expected_rois,tr,args.age_min,args.age_max)
        split_seed = int(np.random.SeedSequence([args.seed,i]).generate_state(1)[0])
        split = split_groups(qc,args.test_fraction,split_seed,args.age_bin_years)
        cohorts.append(split)
        info["split_seed"]=split_seed
        ds.append(info)
    if ds[0]["timeseries_sha256"]==ds[1]["timeseries_sha256"]:
        raise ValueError("Both cohorts contain identical time-series files.")
    all_qc = pd.concat(cohorts,ignore_index=True)
    balance=balance_table(all_qc)
    splits=all_qc[["cohort","array_index","ID","group_id","split","eligible","exclusion_reason"]]
    # Conventional sample-duration calculation N*TR. Crop after resampling and
    # before smoothing in later adapters, then apply identical difference handling.
    common_n = int(math.floor(min(v["duration_seconds"] for v in ds)/args.target_tr+1e-10))
    observed_n = common_n - int(cfg.preprocess.fill_first_diff=="drop")
    if observed_n<2 or (cfg.preprocess.smooth and cfg.preprocess.smooth_window>common_n):
        raise ValueError("Common temporal support is too short for configured preprocessing.")
    age_support = [c.loc[c.eligible,"age_years"] for c in cohorts]
    lo=max(float(x.min()) for x in age_support); hi=min(float(x.max()) for x in age_support)
    pending=[]
    if not args.confirm_roi_order:
        pending.append("Confirm shared atlas and ROI order; arrays do not encode ROI labels.")
    if not args.confirm_criteria:
        pending.append("Review and explicitly confirm proposed evaluation rules.")
    for name in ("reliability_margin","min_matched_similarity","min_match_coverage","min_specificity"):
        if getattr(args,name) is None:
            pending.append(f"Prespecify {name}.")
    if lo>hi:
        pending.append("Cohort age ranges do not overlap; biological comparison needs a revised design.")
    if args.simulation_policy=="deferred":
        pending.append("Decide whether 06 is required or omitted before the final parameter lock.")
    if args.simulation_policy=="required" and args.simulation_ari_margin is None:
        pending.append("Prespecify simulation ARI margin if 06 is required.")
    roi_hash=None
    if args.roi_order_file:
        roi_hash=file_digest(args.roi_order_file.expanduser().resolve())
    try:
        version=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,
            stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        version=None
    protocol = dict(schema_version=1,status="criteria_pending" if pending else "protocol_confirmed",
        split_status="frozen",created_at=datetime.now(timezone.utc).isoformat(),
        pending_decisions=pending,settings=dict(
            seed=args.seed,test_fraction=args.test_fraction,age_bin_years=args.age_bin_years,
            age_min=args.age_min,age_max=args.age_max,stratification="median group age in fixed-width bins",
            primary_k=args.primary_k,k_grid=cfg.hmm.n_hidden_states_values,
            deviation_thresholds=cfg.symbolic.deviation_thresholds,
            momentum_thresholds=cfg.symbolic.momentum_thresholds,
            starts=args.starts,seed_repeats=args.seed_repeats,split_repeats=args.split_repeats,
            bootstrap=args.bootstrap,n_iter=cfg.hmm.n_iter,tol=cfg.hmm.tol,
            gaussian_covariance_type=cfg.gaussian_hmm.covariance_type,
            gaussian_min_covar=cfg.gaussian_hmm.min_covar,
            fit_seeds=[int(v) for v in np.random.SeedSequence([args.seed,100]).generate_state(max(args.starts,args.seed_repeats))],
            split_half_seeds=[int(v) for v in np.random.SeedSequence([args.seed,101]).generate_state(args.split_repeats)],
            bootstrap_seed=int(np.random.SeedSequence([args.seed,102]).generate_state(1)[0]),
            age_weight=0,sequence_unit="subject_roi"),
        cohorts=ds,temporal_support=dict(target_tr_seconds=args.target_tr,
            common_samples_before_differencing=common_n,common_samples_observed=observed_n,
            common_duration_seconds=common_n*args.target_tr,
            crop_stage="after resampling, before smoothing/standardization",
            upsampling_required=any(x["source_tr_seconds"]>args.target_tr for x in ds),
            preprocessing={**asdict(cfg.preprocess), "downsample": True,
                "source_tr_seconds": "per cohort", "target_tr_seconds": args.target_tr}),
        roi_order=dict(expected_rois=args.expected_rois,user_confirmed=args.confirm_roi_order,
            reference_file=str(args.roi_order_file) if args.roi_order_file else None,sha256=roi_hash),
        common_age_support_years=[lo,hi] if lo<=hi else None,
        model_families=dict(M1="Gaussian deviation",M2="Gaussian deviation+momentum",
            M3="Categorical deviation",M4="MomentumHMM deviation+momentum"),
        rules=dict(simulation_policy=args.simulation_policy,simulation_ari_margin=args.simulation_ari_margin,
            reliability_margin=args.reliability_margin,min_matched_similarity=args.min_matched_similarity,
            min_match_coverage=args.min_match_coverage,min_specificity=args.min_specificity,
            min_state_fo=cfg.score.min_state_fo,short_mdt_threshold_samples=cfg.score.short_mdt_threshold,
            profile="common continuous deviation/momentum joint histogram; equal participant weighting",
            profile_grid=dict(bins_per_axis=16,range_each_axis=[-4.0,4.0],
                tails="clip to edge bins",probability_smoothing=1e-8,
                state_assignment="Viterbi hard labels; identical code and support for all families",
                note="proposed fixed grid; confirm before model fitting"),
            similarity="1 - Hellinger distance (proposed)",matching="Hungarian; weak/invalid pairs retained as failures",
            specificity="mean matched similarity minus mean unmatched similarity; report absolute similarity and coverage",
            selection="viability and within-cohort reliability gates, then development cross-cohort reproducibility; no age selection",
            inference="paired participant/group resampling; 95% confidence intervals; fixed development matches at test",
            simulation_claim_limit="If 06 omitted/deferred, latent-state recovery non-inferiority is not established."),
        limitations=["Both cohorts were previously explored; holdout is internal confirmation, not untouched external replication.",
            "Split/QC verifies array identity and raw finite/variance criteria, not full acquisition quality or physiological state validity.",
            "Grouping and common atlas order require accurate user metadata.",
            "Criteria pending means no formal model acceptance/rejection until resolved."],
        provenance=dict(config_path=str(args.config.resolve()),config_sha256=file_digest(args.config),
            code_sha256=file_digest(Path(__file__)),git_commit=version,python=platform.python_version(),
            numpy=np.__version__,pandas=pd.__version__))
    out.parent.mkdir(parents=True,exist_ok=True)
    # Write atomically on the same filesystem; no partially published protocol.
    with tempfile.TemporaryDirectory(prefix=".protocol-",dir=out.parent) as tmp:
        tmp=Path(tmp)
        splits.to_csv(tmp/"subject_splits.csv",index=False)
        all_qc.drop(columns=["age_years","gender"]).to_csv(tmp/"subject_qc.csv",index=False)
        pd.DataFrame(ds).to_csv(tmp/"dataset_qc.csv",index=False)
        balance.to_csv(tmp/"split_balance.csv",index=False)
        protocol["subject_splits_sha256"]=file_digest(tmp/"subject_splits.csv")
        (tmp/"protocol.json").write_text(json.dumps(protocol,indent=2,allow_nan=False),encoding="utf-8")
        if out.exists():
            raise FileExistsError(out)
        os.rename(tmp,out)
    print(balance.to_string(index=False),flush=True)
    print(f"Protocol status: {protocol['status']}; {len(pending)} pending decisions")
    print(f"Results: {out}",flush=True)
    return out


def main(argv=None):
    run(parse_args(argv))
