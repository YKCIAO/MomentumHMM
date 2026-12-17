"""Validation 01: common continuous state profiles and matching.

Core HMMs are unchanged. Only Viterbi labels on the same continuous feature
support are compared. No fitting, age selection or ROI enrichment is performed.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.utils.provenance import file_digest, verify_digest
from src.validation.threshold import features, select_development

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProfileSpec:
    bins_per_axis: int = 16
    low: float = -4.0
    high: float = 4.0
    probability_smoothing: float = 1e-8
    # Defaults enforce mathematical support, not scientific adequacy.
    min_observations: int = 1
    min_groups: int = 1

    def __post_init__(self):
        if (not isinstance(self.bins_per_axis, int) or self.bins_per_axis < 2
                or not np.isfinite([self.low, self.high, self.probability_smoothing]).all()
                or self.low >= self.high or self.probability_smoothing < 0
                or not isinstance(self.min_observations, int) or self.min_observations < 1
                or not isinstance(self.min_groups, int) or self.min_groups < 1):
            raise ValueError("Invalid common profile specification.")

    @property
    def edges(self):
        return np.linspace(self.low, self.high, self.bins_per_axis + 1)

    @classmethod
    def from_protocol(cls, protocol, min_observations=1, min_groups=1):
        g = protocol["rules"]["profile_grid"]
        if g["tails"] != "clip to edge bins" or not g["state_assignment"].startswith("Viterbi hard labels"):
            raise ValueError("Unsupported frozen state profile rules.")
        return cls(g["bins_per_axis"], *g["range_each_axis"], g["probability_smoothing"],
                   min_observations, min_groups)


@dataclass
class StateProfiles:
    spec: ProfileSpec
    probabilities: np.ndarray  # [K, bins, bins]; NaN for invalid states
    observations: np.ndarray
    supporting_groups: np.ndarray
    total_groups: int
    valid: np.ndarray
    mean_group_fo: np.ndarray
    pooled_means: np.ndarray
    pooled_sd: np.ndarray
    clipped_fraction: np.ndarray
    role: str
    cohort: str
    protocol_sha256: str | None


def _check_alignment(recording_ids, groups, sequence_recording_ids, sequence_roi_ids,
                     lengths, n_rois, n_timepoints, labels, n_states):
    """Check exact recording-major, ROI-major decode order; no implicit relabeling."""
    ids = np.asarray(recording_ids, dtype=str)
    groups = np.asarray(groups, dtype=str)
    sid = np.asarray(sequence_recording_ids, dtype=str)
    rid = np.asarray(sequence_roi_ids)
    lens = np.asarray(lengths)
    s = np.asarray(labels)
    if (ids.ndim != 1 or len(ids) == 0 or len(set(ids)) != len(ids)
            or np.any(np.char.strip(ids) == "") or groups.shape != ids.shape
            or np.any(np.char.strip(groups) == "") or n_rois < 1 or n_timepoints < 2
            or not isinstance(n_states, (int, np.integer)) or n_states < 2):
        raise ValueError("Invalid recording/group IDs or sequence dimensions.")
    if not np.array_equal(sid, np.repeat(ids, n_rois)):
        raise ValueError("Decoded recording IDs/order do not match feature recordings.")
    if not np.issubdtype(rid.dtype, np.integer) or not np.array_equal(rid, np.tile(np.arange(n_rois), len(ids))):
        raise ValueError("Decoded ROI IDs/order do not match canonical feature order.")
    if not np.issubdtype(lens.dtype, np.integer) or not np.array_equal(lens, np.full(len(ids)*n_rois, n_timepoints)):
        raise ValueError("Decoded sequence lengths differ from continuous support.")
    if (s.ndim != 1 or not np.issubdtype(s.dtype, np.integer)
            or s.size != len(ids)*n_rois*n_timepoints or (s < 0).any() or (s >= n_states).any()):
        raise ValueError("Expected flat integer Viterbi labels on exact feature support.")
    return ids, groups, s.astype(np.int64,copy=False).reshape(len(ids), n_rois, n_timepoints)


def _build_profiles(recordings, groups, labels, spec, n_states, role, cohort, protocol_sha256):
    """Accumulate each group's state histograms; average conditional probabilities
    over groups that visit each state. Raw pooled moments are diagnostic only.
    """
    group_names, group_indices = np.unique(groups, return_inverse=True)
    ng = len(group_names)
    b = spec.bins_per_axis
    edges = spec.edges
    group_hist = np.zeros((ng, n_states, b*b), dtype=np.int64)
    counts = np.zeros(n_states, dtype=np.int64)
    sums = np.zeros((n_states, 2), dtype=float)
    squares = np.zeros_like(sums)
    clipped = np.zeros(n_states, dtype=np.int64)
    seen = 0
    for i, (x, dx) in enumerate(recordings):
        if i >= len(groups):
            raise ValueError("More feature recordings than decoded recordings.")
        a, m = np.asarray(x), np.asarray(dx)
        if a.shape != labels[i].shape or m.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(m).all():
            raise ValueError("Continuous feature shape or values invalid.")
        a, m, s = a.ravel(), m.ravel(), labels[i].ravel()
        ai = np.clip(np.searchsorted(edges, a, side="right")-1, 0, b-1)
        mi = np.clip(np.searchsorted(edges, m, side="right")-1, 0, b-1)
        h = np.bincount(s*b*b + ai*b + mi, minlength=n_states*b*b).reshape(n_states, b*b)
        group_hist[group_indices[i]] += h
        counts += np.bincount(s, minlength=n_states)
        for axis, v in enumerate((a,m)):
            sums[:,axis] += np.bincount(s, weights=v, minlength=n_states)
            squares[:,axis] += np.bincount(s, weights=np.square(v.astype(float)), minlength=n_states)
        outside = (a < spec.low) | (a > spec.high) | (m < spec.low) | (m > spec.high)
        clipped += np.bincount(s[outside], minlength=n_states)
        seen += 1
    if seen != len(groups):
        raise ValueError("Fewer feature recordings than decoded recordings.")
    group_counts = group_hist.sum(axis=-1)
    support = (group_counts > 0).sum(axis=0)
    valid = (counts >= spec.min_observations) & (support >= spec.min_groups)
    p = np.full((n_states, b*b), np.nan)
    for k in np.flatnonzero(valid):
        active = group_counts[:, k] > 0
        # Combine multiple recordings within each group before equal-group weighting.
        v = (group_hist[active,k] / group_counts[active,k,None]).mean(axis=0)
        v += spec.probability_smoothing
        p[k] = v / v.sum()
    mean_fo = (group_counts / group_counts.sum(axis=1, keepdims=True)).mean(axis=0)
    means = np.divide(sums, counts[:,None], out=np.full_like(sums,np.nan), where=counts[:,None]>0)
    avg_sq = np.divide(squares, counts[:,None], out=np.full_like(squares,np.nan), where=counts[:,None]>0)
    sd = np.sqrt(np.maximum(avg_sq-means**2, 0))
    clipped_fraction = np.divide(clipped, counts, out=np.full(n_states,np.nan), where=counts>0)
    return StateProfiles(spec, p.reshape(n_states,b,b), counts, support, ng, valid, mean_fo,
                         means, sd, clipped_fraction, role, cohort, protocol_sha256)


def build_common_state_profiles(x_std, dx_std, labels, *, recording_ids, group_ids,
                                sequence_recording_ids, sequence_roi_ids, lengths,
                                n_states, spec=None):
    """Array adapter for synthetic checks. Real cohorts must use the protocol adapter.

    x_std/dx_std: [recording, ROI, time]; labels: flat Viterbi state vector.
    Decoder IDs refer to actual recording IDs, repeated once per ROI, not
    arbitrary model-local indices. No fitting or preprocessing is performed here.
    """
    x, dx = np.asarray(x_std), np.asarray(dx_std)
    if x.ndim != 3 or dx.shape != x.shape or x.shape[0] != len(recording_ids):
        raise ValueError("Expected aligned [recording,ROI,time] features.")
    _, groups, states = _check_alignment(recording_ids, group_ids, sequence_recording_ids,
                                       sequence_roi_ids, lengths, *x.shape[1:], labels, n_states)
    return _build_profiles(zip(x,dx), groups, states, spec or ProfileSpec(), n_states,
                           "synthetic", "synthetic", None)


def _read_protocol(protocol_dir):
    directory = Path(protocol_dir).expanduser().resolve()
    path = directory/"protocol.json"
    digest = file_digest(path)
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if (protocol["schema_version"] != 1 or protocol["split_status"] != "frozen"
            or protocol["settings"]["sequence_unit"] != "subject_roi"):
        raise ValueError("Expected frozen Validation 00 subject-ROI protocol.")
    return protocol, digest


def build_profiles_from_protocol(protocol_dir, cohort, role, labels, *, recording_ids,
                                 sequence_recording_ids, sequence_roi_ids, lengths,
                                 n_states, min_observations=1, min_groups=1):
    """Real-data adapter. Recomputes the frozen continuous features from verified
    inputs, once per selected recording, without fitting any HMM. Caller supplies
    labels from a model decoded on precisely that same preprocessed support.
    """
    if role not in ("development", "test"):
        raise ValueError("Expected development or test split role.")
    protocol, digest = _read_protocol(protocol_dir)
    if not protocol["roi_order"]["user_confirmed"]:
        raise ValueError("Confirm shared ROI order in the protocol before building real profiles.")
    spec = ProfileSpec.from_protocol(protocol, min_observations, min_groups)
    directory = Path(protocol_dir).expanduser().resolve()
    split_path = directory/"subject_splits.csv"
    verify_digest(split_path, protocol["subject_splits_sha256"])
    splits = pd.read_csv(split_path, dtype={"ID":"string", "group_id":"string"})
    info = next((v for v in protocol["cohorts"] if v["cohort"] == cohort), None)
    if info is None:
        raise ValueError("Cohort not found in frozen protocol.")
    data_dir = Path(info["directory"])
    raw, _ = select_development(info, splits, data_dir/"timeseries.npy", data_dir/"metadata.csv")
    cohort_rows = splits[splits.cohort == cohort]
    available = cohort_rows[cohort_rows.split == role].set_index("ID")
    ids = np.asarray(recording_ids, dtype=str)
    if ids.ndim != 1 or len(ids)==0 or not set(ids).issubset(set(available.index)):
        raise ValueError("Requested recordings are outside the frozen split role.")
    chosen = available.loc[list(ids)]
    if set(available.index[available.group_id.isin(chosen.group_id)]) != set(ids):
        raise ValueError("Selected recordings must include all eligible recordings of each selected group.")
    if not chosen.eligible.astype(str).str.lower().eq("true").all():
        raise ValueError("Requested recordings include ineligible data.")
    support = protocol["temporal_support"]
    nr, nt = info["n_rois"], support["common_samples_observed"]
    _, groups, states = _check_alignment(ids, chosen.group_id.to_numpy(),
                                       sequence_recording_ids, sequence_roi_ids, lengths,
                                       nr, nt, labels, n_states)
    # A subset may be used for repeated development split halves. Do not select
    # only favorable states or silently discard failed recordings.
    return _build_profiles((features(raw[i:i+1], info, support) for i in chosen.array_index),
                           groups, states, spec, n_states, role, cohort, digest)


def compute_state_similarity(first, second):
    """Return bounded Hellinger similarity matrix; NaN means unavailable, not zero."""
    if first.spec != second.spec or first.protocol_sha256 != second.protocol_sha256:
        raise ValueError("Common profile specifications/protocols differ.")
    a, b = first.probabilities, second.probabilities
    out = np.full((len(a),len(b)), np.nan)
    for i in np.flatnonzero(first.valid):
        for j in np.flatnonzero(second.valid):
            d = np.sqrt(.5*np.square(np.sqrt(a[i])-np.sqrt(b[j])).sum())
            out[i,j] = np.clip(1-d, 0, 1)
    return out


def _evaluate_pairs(matrix, pairs, min_similarity=None):
    k = matrix.shape[0]
    if matrix.shape != (k,k) or k < 2:
        raise ValueError("Primary matching requires equal K >= 2.")
    pairs = np.asarray(pairs)
    if (pairs.shape != (k,2) or not np.issubdtype(pairs.dtype,np.integer)
            or not np.array_equal(np.sort(pairs[:,0]),np.arange(k))
            or not np.array_equal(np.sort(pairs[:,1]),np.arange(k))):
        raise ValueError("Fixed pairs must be a complete one-to-one permutation.")
    if min_similarity is not None and (not np.isfinite(min_similarity) or not 0<=min_similarity<=1):
        raise ValueError("Invalid minimum similarity.")
    mask = np.zeros_like(matrix,dtype=bool)
    mask[pairs[:,0],pairs[:,1]] = True
    valid = np.isfinite(matrix)
    # Keep unavailable pairs in the denominator with zero contribution. Report
    # validity separately; specificity alone cannot establish adequacy.
    scored = np.where(valid,matrix,0.0)
    matched = scored[mask].mean()
    unmatched = scored[~mask].mean()
    values = matrix[pairs[:,0],pairs[:,1]]
    valid_count = int(np.isfinite(values).sum())
    strong_count = None if min_similarity is None else int((np.isfinite(values)&(values>=min_similarity)).sum())
    rows = [dict(state_a=int(i), state_b=int(j), similarity=float(v) if np.isfinite(v) else None,
                 valid_pair=bool(np.isfinite(v)),
                 meets_min_similarity=None if min_similarity is None else bool(np.isfinite(v) and v>=min_similarity))
            for (i,j),v in zip(pairs,values)]
    return dict(pairs=rows, matched_similarity=float(matched), unmatched_similarity=float(unmatched),
                specificity=float(matched-unmatched), valid_matched_count=valid_count,
                valid_matched_fraction=valid_count/k, valid_matrix_fraction=float(valid.mean()),
                strong_matched_count=strong_count, strong_matched_fraction=None if strong_count is None else strong_count/k,
                min_similarity=min_similarity, n_states=k)


def match_states(first, second, min_similarity=None):
    """Optimize correspondence only with development or synthetic profiles."""
    if first.role != second.role or first.role not in ("development","synthetic"):
        raise ValueError("Matching is development-only; use evaluate_fixed_matches for reserved profiles.")
    matrix = compute_state_similarity(first,second)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Primary matching requires equal K.")
    # Invalid pairs have lower preference than any valid pair. Full assignment
    # remains explicit even when a state has no supported profile.
    r,c = linear_sum_assignment(-np.where(np.isfinite(matrix),matrix,-1.0))
    return matrix, _evaluate_pairs(matrix,np.column_stack((r,c)),min_similarity)


def evaluate_fixed_matches(first, second, fixed_pairs, min_similarity=None):
    """Score a complete locked correspondence without optimizing it again."""
    if first.role != second.role:
        raise ValueError("Cannot compare different split roles.")
    matrix = compute_state_similarity(first,second)
    return matrix, _evaluate_pairs(matrix,fixed_pairs,min_similarity)


def qc_rows(profile,name):
    return [dict(profile=name,state=k,valid=bool(profile.valid[k]),
                 n_observations=int(profile.observations[k]),n_supporting_groups=int(profile.supporting_groups[k]),
                 total_groups=profile.total_groups,group_mean_fo=float(profile.mean_group_fo[k]),
                 deviation_pooled_mean=profile.pooled_means[k,0],momentum_pooled_mean=profile.pooled_means[k,1],
                 deviation_pooled_sd=profile.pooled_sd[k,0],momentum_pooled_sd=profile.pooled_sd[k,1],
                 clipped_fraction=profile.clipped_fraction[k]) for k in range(len(profile.valid))]


def synthetic_profiles(spec,seed):
    """Known alignment, label permutation, collapse and identical-state cases."""
    rng = np.random.default_rng(seed)
    n,nr,nt,k = 6,2,120,3
    ids = np.array([f"synthetic-{i}" for i in range(n)])
    groups = ids.copy()
    # Each state has a distinct continuous cloud; not a fitted generative HMM.
    truth = np.tile(np.repeat(np.arange(k),nt//k),(n,nr,1))
    means = np.array([[0,0],[1.8,1.8],[-1.8,-1.8]])
    x = means[truth,0]+rng.normal(0,.35,truth.shape)
    m = means[truth,1]+rng.normal(0,.35,truth.shape)
    permutation = np.array([2,0,1])
    kwargs = dict(recording_ids=ids,group_ids=groups,sequence_recording_ids=np.repeat(ids,nr),
                  sequence_roi_ids=np.tile(np.arange(nr),n),lengths=np.full(n*nr,nt),n_states=k,spec=spec)
    # Make the three conditional distributions exactly identical by copying
    # the same feature segment into all three state blocks.
    xx = np.tile(x[:,:,:nt//k],(1,1,k))
    mm = np.tile(m[:,:,:nt//k],(1,1,k))
    return {"reference":build_common_state_profiles(x,m,truth.ravel(),**kwargs),
            "permuted":build_common_state_profiles(x,m,permutation[truth].ravel(),**kwargs),
            "collapsed":build_common_state_profiles(x,m,np.zeros(truth.size,dtype=int),**kwargs),
            "indistinct":build_common_state_profiles(xx,mm,truth.ravel(),**kwargs)}, permutation


def run(protocol_dir=None, output=None, seed=188):
    """Run only synthetic verification; protocol supplies the grid, not real data."""
    if seed < 0:
        raise ValueError("Seed must be nonnegative.")
    protocol, digest = _read_protocol(protocol_dir) if protocol_dir is not None else (None,None)
    spec = ProfileSpec.from_protocol(protocol) if protocol else ProfileSpec()
    profiles, permutation = synthetic_profiles(spec,seed)
    comparisons = [("identity","reference","reference"),("permutation","reference","permuted"),
                   ("collapse","reference","collapsed"),("indistinct","indistinct","indistinct")]
    summary, matrices, matches = [],[],[]
    for name,a,b in comparisons:
        matrix, result = match_states(profiles[a],profiles[b])
        if name=="identity":
            passed = np.isclose(result["matched_similarity"],1) and result["valid_matched_count"]==3
        elif name=="permutation":
            passed = np.isclose(result["matched_similarity"],1) and all(permutation[r["state_a"]]==r["state_b"] for r in result["pairs"])
        elif name=="collapse":
            passed = result["valid_matched_count"]==1 and result["matched_similarity"]<=1/3+1e-12
        else:
            passed = abs(result["specificity"])<1e-10
        summary.append(dict(case=name, passed=bool(passed), **{k:v for k,v in result.items() if k!="pairs"}))
        for i,j in np.ndindex(matrix.shape):
            matrices.append(dict(case=name,state_a=i,state_b=j,similarity=matrix[i,j],valid=bool(np.isfinite(matrix[i,j]))))
        matches.extend(dict(case=name,**row) for row in result["pairs"])
    if not all(r["passed"] for r in summary):
        raise RuntimeError(f"Synthetic profile checks failed: {summary}")
    out = Path(output or ROOT/"validation_results/01_common_state_profiles"/
               datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")).expanduser().resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".profiles-",dir=out.parent) as tmp:
        tmp = Path(tmp)
        pd.DataFrame(summary).to_csv(tmp/"synthetic_checks.csv",index=False)
        pd.DataFrame(matrices).to_csv(tmp/"similarity_matrix.csv",index=False)
        pd.DataFrame(matches).to_csv(tmp/"state_matches.csv",index=False)
        pd.DataFrame([row for name,p in profiles.items() for row in qc_rows(p,name)]).to_csv(tmp/"profile_qc.csv",index=False)
        np.savez_compressed(tmp/"state_profiles.npz", edges=spec.edges,
                            **{name:p.probabilities for name,p in profiles.items()},
                            **{name+"_valid":p.valid for name,p in profiles.items()})
        manifest = dict(mode="synthetic_checks_only",hmm_fits=0,real_recordings_processed=0,
                        seed=seed,protocol_sha256=digest,protocol_status=protocol["status"] if protocol else None,
                        profile_spec=asdict(spec),code_sha256=file_digest(Path(__file__)),
                        weighting="equal supporting-group conditional distributions, pooled within each group",
                        tails="clip to edge bins",assignment="hard Viterbi labels for real data",
                        similarity="1 - Hellinger distance",invalid_pair_scoring="zero contribution, full K denominator",
                        note="Synthetic correctness checks only; support minima are mathematical, not scientific adequacy gates.")
        (tmp/"profile_specification.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
        if out.exists():
            raise FileExistsError(out)
        os.rename(tmp,out)
    print(f"Passed {len(summary)} synthetic profile checks; 0 HMM fits. Results: {out}",flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol-dir",type=Path,help="Optional Validation 00 directory (grid only; no real data)")
    p.add_argument("--output",type=Path,help="New results directory")
    p.add_argument("--seed",type=int,default=188)
    args = p.parse_args(argv)
    run(args.protocol_dir,args.output,args.seed)
