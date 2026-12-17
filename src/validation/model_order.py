"""Validation 03: development-only grouped CV of HMM model order.

This is descriptive viability assessment, not the final threshold or K selection.
No reserved recordings are used for feature extraction, fitting or evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.symbolic.encoding import pair_to_fixed_category
from src.symbolic.thresholding import trinarize
from src.utils.provenance import file_digest, verify_digest
from src.validation.threshold import features, grid_values, select_development
from src.validation.common_state_profiles import (ProfileSpec, _build_profiles,
    _read_protocol, compute_state_similarity, qc_rows)

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ("M1_gaussian_deviation", "M2_gaussian_deviation_momentum")
MOMENTUM = "M4_momentum"


@dataclass(frozen=True)
class Candidate:
    family: str
    k: int
    deviation: float | None = None
    momentum: float | None = None


def candidate_grid(protocol, assessment, k_values=None, deviation_grid=None, momentum_grid=None):
    """Use only the frozen, characterized grid. A subset is explicitly partial."""
    settings = protocol["settings"]
    frozen = grid_values(settings)
    assessed = [(float(v["deviation_threshold"]),float(v["momentum_threshold"]))
                for v in assessment["candidates"]]
    if len(assessed)!=len(frozen) or set(assessed)!=set(frozen):
        raise ValueError("Validation 02 grid does not match frozen protocol.")
    if any(v["decision"]!="not_assessed" for v in assessment["candidates"]):
        raise ValueError("Expected descriptive Validation 02; no automatic candidate filtering.")
    for v in assessment["candidates"]:
        if {f["cohort"] for f in v["cohort_flags"]}!={"HCP","OASIS"}:
            raise ValueError("Both cohorts must be characterized for every threshold.")
    def subset(requested, allowed, name):
        v = list(allowed if requested is None else requested)
        if not v or len(set(v))!=len(v) or not set(v).issubset(set(allowed)):
            raise ValueError(f"{name} must be a nonempty unique subset of the frozen grid.")
        return sorted(v)
    ks = subset(k_values,settings["k_grid"],"K")
    dg = subset(deviation_grid,sorted({d for d,_ in frozen}),"Deviation thresholds")
    mg = subset(momentum_grid,sorted({m for _,m in frozen}),"Momentum thresholds")
    pairs=list(product(dg,mg))
    result=[]
    for k in ks:
        result.extend(Candidate(f,k) for f in BASELINES)
        result.extend(Candidate(MOMENTUM,k,d,m) for d,m in pairs)
    return result, set(ks)==set(settings["k_grid"]) and set(pairs)==set(frozen)


def read_inputs(protocol_dir, threshold_dir):
    protocol, digest = _read_protocol(protocol_dir)
    directory=Path(protocol_dir).expanduser().resolve()
    split_path=directory/"subject_splits.csv"
    verify_digest(split_path,protocol["subject_splits_sha256"])
    splits=pd.read_csv(split_path,dtype={"ID":"string","group_id":"string"})
    if set(splits.cohort)!={"HCP","OASIS"} or {c["cohort"] for c in protocol["cohorts"]}!={"HCP","OASIS"}:
        raise ValueError("Expected the two frozen cohorts.")
    ap=Path(threshold_dir).expanduser().resolve()/"threshold_assessment.json"
    assessment=json.loads(ap.read_text(encoding="utf-8"))
    if (assessment["protocol_sha256"]!=digest or assessment["split_sha256"]!=protocol["subject_splits_sha256"]
            or assessment["split"]!="development" or assessment["mode"]!="descriptive_only"
            or assessment["selection_performed"]):
        raise ValueError("Validation 02 does not correspond to this frozen protocol/development split.")
    return protocol,digest,splits,assessment,file_digest(ap)


def grouped_folds(dev, folds, seed):
    """Paired, deterministic inner folds based on development groups only."""
    groups=dev.group_id.to_numpy(dtype=str)
    unique=np.unique(groups)
    if folds<2 or folds>len(unique):
        raise ValueError("CV folds must be between 2 and the number of development groups.")
    shuffled=np.random.default_rng(seed).permutation(unique)
    result=[]
    for g in np.array_split(shuffled,folds):
        validation=np.flatnonzero(np.isin(groups,g))
        training=np.flatnonzero(~np.isin(groups,g))
        if not len(training) or not len(validation):
            raise ValueError("Empty CV split.")
        result.append((training,validation))
    return result


def cache_features(raw, dev, cohort, support):
    """Preprocess once per development recording, shared across all candidates."""
    size=(len(dev),cohort["n_rois"],support["common_samples_observed"])
    x=np.empty(size,dtype=np.float64)
    dx=np.empty_like(x)
    for i, row in enumerate(dev.itertuples(index=False)):
        try:
            x[i],dx[i]=features(raw[row.array_index:row.array_index+1],cohort,support)
        except ValueError as exc:
            raise ValueError(f"{cohort['cohort']}, development ID {row.ID}: preprocessing failed; "
                             "revise protocol QC rather than silently exclude this recording.") from exc
    return x,dx


def observations(x,dx,candidate):
    if candidate.family==BASELINES[0]:
        obs=np.ascontiguousarray(x.reshape(-1,1))
    elif candidate.family==BASELINES[1]:
        obs=np.stack((x,dx),axis=-1).reshape(-1,2)
    elif candidate.family==MOMENTUM:
        obs=pair_to_fixed_category(trinarize(x,candidate.deviation),
                                   trinarize(dx,candidate.momentum)).astype(np.int64).reshape(-1,1)
    else:
        raise ValueError("Unknown model family.")
    lengths=np.full(x.shape[0]*x.shape[1],x.shape[2],dtype=np.int64)
    return obs,lengths


def fit_one(train,lengths,candidate,settings,seed):
    # Lazy import: budget previews and QC tests need no hmmlearn installation.
    from src.hmm.model import fit_gaussian_hmm, fit_categorical_hmm
    kwargs=dict(n_hidden_states=candidate.k,n_iter=settings["n_iter"],
                tol=settings["tol"],random_state=int(seed),verbose=False)
    if candidate.family==MOMENTUM:
        return fit_categorical_hmm(train,lengths,**kwargs)
    return fit_gaussian_hmm(train,lengths,**kwargs,
        covariance_type=settings["gaussian_covariance_type"],min_covar=settings["gaussian_min_covar"])


def select_fit(train,lengths,candidate,settings,fit_seeds):
    """Keep all starts; select by training likelihood alone, never CV validation."""
    best=None
    records=[]
    for seed in fit_seeds:
        try:
            model=fit_one(train,lengths,candidate,settings,seed)
            score=float(model.score(train,lengths=lengths))
            history=np.asarray(model.monitor_.history,dtype=float)
            if not np.isfinite(score) or not history.size or not np.isfinite(history).all():
                raise ValueError("Nonfinite training likelihood/history.")
            for key in ("startprob_","transmat_","emissionprob_"):
                if hasattr(model,key):
                    p=np.asarray(getattr(model,key))
                    if not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=-1),1):
                        raise ValueError(f"Invalid fitted probability: {key}")
            delta=float(history[-1]-history[-2]) if len(history)>=2 else None
            converged=delta is not None and 0<=delta<settings["tol"]
            records.append(dict(seed=int(seed),status="ok",train_log_likelihood=score,
                converged=bool(converged),iterations=int(model.monitor_.iter),last_delta=delta,error=""))
            if best is None or score>best[0]:
                best=(score,model,int(seed),bool(converged))
        except Exception as exc:
            records.append(dict(seed=int(seed),status="failed",error=f"{type(exc).__name__}: {exc}"))
    for row in records:
        row["selected"]=best is not None and row["seed"]==best[2] and row["status"]=="ok"
    return best,records


def dwell_stats(labels,k,tr):
    """Pooled episode statistics, strictly within each ROI sequence."""
    a=np.asarray(labels).reshape(-1,labels.shape[-1])
    counts=np.bincount(a.ravel(),minlength=k)
    changes=a[:,1:]!=a[:,:-1]
    visits=np.bincount(a[:,0],minlength=k)+np.bincount(a[:,1:][changes],minlength=k)
    mdt=np.divide(counts,visits,out=np.full(k,np.nan),where=visits>0)
    # One-sample visits, including episodes clipped at recording boundaries.
    start=np.ones_like(a,dtype=bool);end=np.ones_like(a,dtype=bool)
    start[:,1:]=changes;end[:,:-1]=changes
    single=np.bincount(a[start&end],minlength=k)
    return mdt,mdt*tr,visits,np.divide(single,visits,out=np.full(k,np.nan),where=visits>0),float(changes.mean())


def quality(x,dx,labels,groups,candidate,protocol,digest,cohort):
    k=candidate.k
    if (labels.shape!=x.shape or not np.issubdtype(labels.dtype,np.integer)
            or (labels<0).any() or (labels>=k).any()):
        raise ValueError("Invalid Viterbi state labels.")
    labels=labels.astype(np.int64,copy=False)
    # From exactly the same aligned cached arrays passed to the fitted model;
    # all selected records were checked by select_development.
    profile=_build_profiles(zip(x,dx),groups,labels,ProfileSpec.from_protocol(protocol),
                            k,"development",cohort,digest)
    s=compute_state_similarity(profile,profile)
    offdiag=~np.eye(k,dtype=bool)
    raw=s[offdiag]
    separation=np.where(np.isfinite(raw),1-raw,0)
    rules=protocol["rules"]
    tr=protocol["temporal_support"]["target_tr_seconds"]
    mdt,mdt_seconds,visits,single,switching=dwell_stats(labels,k,tr)
    fo=profile.mean_group_fo
    enough=(fo>=rules["min_state_fo"])&profile.valid
    short=np.isfinite(mdt)&(mdt<rules["short_mdt_threshold_samples"])
    # These are descriptive flags copied from 00; no adequacy decision.
    state_rows=qc_rows(profile,"cv_validation")
    for j,row in enumerate(state_rows):
        other=np.delete(s[j],j)
        row.update(mdt_pooled_samples=mdt[j],mdt_pooled_seconds=mdt_seconds[j],
                   visits_pooled=int(visits[j]),single_sample_visit_fraction=single[j],
                   meets_min_fo=bool(enough[j]),short_mdt=bool(short[j]),
                   max_other_state_similarity=float(np.nanmax(other)) if np.isfinite(other).any() else np.nan)
    summary=dict(observed_states=int(profile.valid.sum()),states_meeting_fo=int(enough.sum()),
        short_mdt_states=int(short.sum()),min_group_mean_fo=float(fo.min()),max_group_mean_fo=float(fo.max()),
        fo_entropy=float(-np.sum(fo[fo>0]*np.log(fo[fo>0]))/np.log(k)),
        mean_offdiag_separation=float(separation.mean()),min_offdiag_separation=float(separation.min()),
        valid_offdiag_fraction=float(np.isfinite(raw).mean()),state_switching_rate=switching)
    return summary,state_rows,profile,s


def save_selected(folder, model, profile, matrix, candidate):
    """Persist numerical parameters and continuous validation profile, not pickle."""
    fields=dict(startprob=model.startprob_,transmat=model.transmat_,
                profile_probabilities=profile.probabilities,profile_valid=profile.valid,
                profile_edges=profile.spec.edges,profile_similarity=matrix)
    if candidate.family==MOMENTUM:
        fields["emissionprob"]=model.emissionprob_
    else:
        fields.update(means=model.means_,covars=model.covars_,
                      covariance_type=np.asarray(model.covariance_type))
    np.savez_compressed(folder,**fields)


def summarize(frame):
    rows=[]
    for keys,g in frame.groupby(["cohort","family","k","deviation_threshold","momentum_threshold"],dropna=False,sort=True):
        ok=g[g.status=="ok"]
        row=dict(zip(["cohort","family","k","deviation_threshold","momentum_threshold"],keys),
                 n_folds=len(g),successful_folds=len(ok),failed_folds=len(g)-len(ok),
                 converged_folds=int(ok["selected_converged"].eq(True).sum()) if len(ok) else 0,
                 attempted_starts=int(g.attempted_starts.sum()),failed_starts=int(g.failed_starts.sum()))
        for key in ("validation_log_likelihood_per_observation","observed_states","states_meeting_fo",
                    "short_mdt_states","min_group_mean_fo","mean_offdiag_separation",
                    "min_offdiag_separation","valid_offdiag_fraction","state_switching_rate"):
            v=ok[key] if key in ok else pd.Series(dtype=float)
            row["mean_"+key]=v.mean()
            row["min_"+key]=v.min()
        row["scientific_decision"]="not_assessed"
        rows.append(row)
    return pd.DataFrame(rows)


def likelihood_plots(summary,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder=out/"likelihood_curves";folder.mkdir()
    for i,(keys,g) in enumerate(summary.groupby(["cohort","family","deviation_threshold","momentum_threshold"],dropna=False)):
        fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
        ax.plot(g.k,g.mean_validation_log_likelihood_per_observation,marker="o")
        ax.set(xlabel="K",ylabel="Validation log likelihood / observation",title=f"{keys[0]} | {keys[1]}"+
               (f"\ndev={keys[2]}, mom={keys[3]}" if keys[1]==MOMENTUM else ""))
        ax.set_xticks(g.k.tolist());ax.grid(alpha=.2)
        fig.savefig(folder/f"{i:03d}.png",dpi=140);plt.close(fig)


def run(args):
    protocol,digest,splits,assessment,assessment_digest=read_inputs(args.protocol_dir,args.threshold_dir)
    candidates,complete=candidate_grid(protocol,assessment,args.k_values,args.deviation_grid,args.momentum_grid)
    settings=protocol["settings"]
    seeds=settings["fit_seeds"][:settings["starts"]]
    if len(seeds)!=settings["starts"] or len(set(seeds))!=len(seeds):
        raise ValueError("Invalid frozen fit-seed budget.")
    frozen_cohorts=protocol["cohorts"]
    frozen_names=[info["cohort"] for info in frozen_cohorts]
    requested=frozen_names if args.cohorts is None else list(args.cohorts)
    if not requested or len(set(requested))!=len(requested) or not set(requested).issubset(set(frozen_names)):
        raise ValueError("Cohorts must be a nonempty unique subset of the frozen cohorts.")
    # Preserve the frozen cohort index when deriving fold seeds, so a cohort
    # has exactly the same folds whether run alone or alongside the other.
    cohorts=[info for info in frozen_cohorts if info["cohort"] in requested]
    selected_names=[info["cohort"] for info in cohorts]
    complete_cohort_scope=set(selected_names)==set(frozen_names)
    plans=[]
    fold_rows=[]
    for i,info in enumerate(frozen_cohorts):
        name=info["cohort"]
        if name not in selected_names:
            continue
        dev=splits[(splits.cohort==name)&(splits.split=="development")].sort_values("array_index").reset_index(drop=True)
        if dev.empty or not dev.eligible.astype(str).str.lower().eq("true").all():
            raise ValueError("Missing or invalid development recordings.")
        if set(dev.group_id)&set(splits[(splits.cohort==name)&(splits.split=="test")].group_id):
            raise ValueError("Frozen groups overlap the reserved set.")
        folds=grouped_folds(dev,args.folds,int(np.random.SeedSequence([settings["seed"],303,i]).generate_state(1)[0]))
        plans.append((info,dev,folds))
        for j,(train,val) in enumerate(folds):
            for role,idx in (("train",train),("cv_validation",val)):
                fold_rows.extend(dict(cohort=name,fold=j,role=role,ID=str(dev.ID.iloc[q]),
                    group_id=str(dev.group_id.iloc[q]),array_index=int(dev.array_index.iloc[q])) for q in idx)
    nfits=len(cohorts)*args.folds*len(candidates)*len(seeds)
    print(f"Selected cohorts: {selected_names}; scope: {'full' if complete_cohort_scope and complete else 'partial'}",flush=True)
    print(f"Planned fits: {len(cohorts)} cohorts x {args.folds} folds x {len(candidates)} candidates x {len(seeds)} starts = {nfits}",flush=True)
    for info,dev,folds in plans:
        print(f"{info['cohort']}: {len(dev)} development recordings; "
              f"{info['n_rois']} ROIs x {protocol['temporal_support']['common_samples_observed']} observations per recording; "
              f"fold sizes {[(len(a),len(b)) for a,b in folds]}",flush=True)
    if args.dry_run:
        print("Dry run: no signal processing, no model fits, no output files.",flush=True)
        return None
    if nfits>args.max_fits:
        raise ValueError(f"Planned {nfits} fits exceed max_fits={args.max_fits}; narrow the frozen subset or explicitly raise the cap.")
    if not protocol["roi_order"]["user_confirmed"]:
        raise ValueError("Confirm shared ROI order in the frozen protocol before real-data comparison.")
    # Fail early if the actual fitter is unavailable, rather than recording every fit as failed.
    from src.hmm.model import fit_gaussian_hmm, fit_categorical_hmm
    out=Path(args.output or ROOT/"validation_results/03_model_order"/
             datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")).expanduser().resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".model-order-",dir=out.parent) as tmp, threadpool_limits(limits=args.threads):
        tmp=Path(tmp)
        models=tmp/"selected_models";models.mkdir()
        pd.DataFrame(fold_rows).to_csv(tmp/"fold_manifest.csv",index=False)
        results,starts,state_rows=[],[],[]
        for info,dev,folds in plans:
            name=info["cohort"]
            path=Path(info["directory"])
            raw,checked=select_development(info,splits,path/"timeseries.npy",path/"metadata.csv")
            if list(checked.ID)!=list(dev.ID):
                raise ValueError("Unexpected development recording order.")
            x,dx=cache_features(raw,dev,info,protocol["temporal_support"])
            for fold,(train_idx,val_idx) in enumerate(folds):
                tx,tm=x[train_idx],dx[train_idx]
                vx,vm=x[val_idx],dx[val_idx]
                groups=dev.group_id.to_numpy(dtype=str)[val_idx]
                for c in candidates:
                    run_id=f"fit_{len(results):05d}"
                    base=dict(run_id=run_id,cohort=name,fold=fold,family=c.family,k=c.k,
                        deviation_threshold=c.deviation,momentum_threshold=c.momentum,
                        n_train_recordings=len(train_idx),n_validation_recordings=len(val_idx),
                        n_train_groups=dev.group_id.iloc[train_idx].nunique(),n_validation_groups=dev.group_id.iloc[val_idx].nunique())
                    print(f"{run_id} {name} fold={fold} {c.family} K={c.k} d={c.deviation} m={c.momentum}",flush=True)
                    started=time.perf_counter()
                    tr,tl=observations(tx,tm,c)
                    va,vl=observations(vx,vm,c)
                    best,attempts=select_fit(tr,tl,c,settings,seeds)
                    starts.extend(dict(base,**r) for r in attempts)
                    rec=dict(base,attempted_starts=len(seeds),failed_starts=sum(r["status"]=="failed" for r in attempts),
                             n_train_observations=len(tr),n_validation_observations=len(va),
                             status="failed",selected_converged=False,error="")
                    if best is None:
                        rec["error"]="All starts failed."
                    else:
                        score,model,seed,converged=best
                        rec.update(selected_seed=seed,selected_converged=converged,
                                   train_log_likelihood_per_observation=score/len(tr))
                        try:
                            vscore=float(model.score(va,lengths=vl))
                            if not np.isfinite(vscore):
                                raise ValueError("Nonfinite validation likelihood.")
                            labels=np.asarray(model.predict(va,lengths=vl))
                            q,rows,profile,matrix=quality(vx,vm,labels.reshape(vx.shape),groups,c,protocol,digest,name)
                            save_selected(models/f"{run_id}.npz",model,profile,matrix,c)
                            state_rows.extend(dict(base,**r) for r in rows)
                            rec.update(q,status="ok",validation_log_likelihood_per_observation=vscore/len(va),
                                       model_file=f"selected_models/{run_id}.npz")
                        except Exception as exc:
                            rec["error"]=f"Validation: {type(exc).__name__}: {exc}"
                    rec["elapsed_seconds"]=time.perf_counter()-started
                    results.append(rec)
                    del tr,tl,va,vl,best
                    if "model" in locals():
                        del model
                del tx,tm,vx,vm
            del x,dx,raw
        frame=pd.DataFrame(results)
        summary=summarize(frame)
        frame.to_csv(tmp/"cv_fold_metrics.csv",index=False)
        pd.DataFrame(starts).to_csv(tmp/"fit_starts.csv",index=False)
        state_columns=["run_id","cohort","fold","family","k","deviation_threshold","momentum_threshold",
            "n_train_recordings","n_validation_recordings","n_train_groups","n_validation_groups",
            "profile","state","valid","n_observations","n_supporting_groups","total_groups","group_mean_fo",
            "deviation_pooled_mean","momentum_pooled_mean","deviation_pooled_sd","momentum_pooled_sd",
            "clipped_fraction","mdt_pooled_samples","mdt_pooled_seconds","visits_pooled",
            "single_sample_visit_fraction","meets_min_fo","short_mdt","max_other_state_similarity"]
        pd.DataFrame(state_rows,columns=state_columns).to_csv(tmp/"state_quality.csv",index=False)
        summary.to_csv(tmp/"model_order_summary.csv",index=False)
        likelihood_plots(summary,tmp)
        manifest=dict(schema_version=1,protocol_sha256=digest,protocol_status=protocol["status"],
            threshold_assessment_sha256=assessment_digest,code_sha256=file_digest(Path(__file__)),
            candidate_count=len(candidates),candidates=[vars(c) for c in candidates],complete_frozen_grid=complete,folds=args.folds,
            fold_manifest_sha256=file_digest(tmp/"fold_manifest.csv"),
            temporal_support=protocol["temporal_support"],fit_settings={k:settings[k] for k in ("n_iter","tol","gaussian_covariance_type","gaussian_min_covar")},
            min_state_fo=protocol["rules"]["min_state_fo"],short_mdt_threshold_samples=protocol["rules"]["short_mdt_threshold_samples"],
            fit_seeds=seeds,planned_fits=nfits,attempted_fits=len(starts),successful_fold_runs=int(frame.status.eq("ok").sum()),
            cohort_count=len(cohorts),cohorts=selected_names,complete_cohort_scope=complete_cohort_scope,
            complete_validation_scope=complete_cohort_scope and complete,
            validation_scope="full" if complete_cohort_scope and complete else "partial",
            threads=args.threads,primary_k=settings["primary_k"],
            split="development_only",selection_performed=False,model_order_decision="not_assessed",
            note="Likelihood comparisons only within the identical model family/cohort/threshold. No age or reserved-test selection.")
        (tmp/"model_order_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
        if out.exists():
            raise FileExistsError(out)
        os.rename(tmp,out)
    print(f"Completed {len(starts)} attempted fits. Successful CV evaluations: {frame.status.eq('ok').sum()}/{len(frame)}. Results: {out}",flush=True)
    return out


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol-dir",type=Path,required=True)
    p.add_argument("--threshold-dir",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--cohorts",choices=["HCP","OASIS"],nargs="+",help="Subset of frozen cohorts; default both")
    p.add_argument("--k-values",type=int,nargs="+")
    p.add_argument("--deviation-grid",type=float,nargs="+")
    p.add_argument("--momentum-grid",type=float,nargs="+")
    p.add_argument("--folds",type=int,default=2)
    p.add_argument("--max-fits",type=int,default=200)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--dry-run",action="store_true")
    args=p.parse_args(argv)
    if args.folds<2 or args.max_fits<1 or args.threads<1:
        p.error("Invalid folds, fit cap or threads.")
    return args


def main(argv=None):
    run(parse_args(argv))
