# Validation 00 — protocol and grouped cohort splits

Implemented. No HMM is fitted, no real dataset is shipped, and no existing
training output is modified. This is the common entry point for subsequent
validation experiments, **not** a model-performance test.

## Inputs

Each cohort directory must contain the three outputs of ConvertMat2Npy.py:

- timeseries.npy, shape [recording, ROI, time]
- metadata.csv, columns ID, Age, Gender; optional participant/family group column
- dataset.npz, matching id, age and timeseries members, plus either `gender`
  (matched against CSV `Gender`) or the OASIS-style `gender_raw` (matched
  against CSV `Gender_raw`). In the latter format, if `gender_code` is
  present it must match CSV `Gender_code` record by record (including missing
  values). Both formats retain CSV `Gender` as the descriptive balance label;
  the code-to-label mapping is not inferred. Verified gender fields are recorded
  in the cohort manifest. Blank/missing/unknown gender labels are reported as
  missing (including when all recordings have missing gender). This does not
  exclude recordings, because splitting uses age and participant groups, not
  gender. No sex/gender values are imputed.

Only open trusted locally generated bundles: the existing converter stores ID
and gender object arrays. The implementation uses a memory-mapped NPY and
streamed SHA256 comparison with the bundled NPY member; the files generated
together by the converter should be byte-identical. If not, stop and regenerate
both together rather than silently accepting a different recording order.
Subject QC reads one recording at a time; it does not allocate the full cohort
in memory, although file hashing/decompression requires disk I/O. It checks
finite values and near-constant ROIs on the original data, and excludes the
affected recordings explicitly; it does not replace full acquisition QC.

Age units MUST be specified for each dataset. The script converts months to
years for splitting/QC only, without modifying original metadata. Age
association outcomes do not participate in selection.

## Run

### PyCharm Run/Debug

Edit `LOCAL_SETTINGS` at the top of `src/run_validation_00_protocol.py`:
set the two cohort directories, verified age units and appropriate grouping
columns (or explicitly confirmed independent IDs). Then run/debug the script
with an empty Parameters field. All other settings are editable in the same
block; `None` omits an option, and optional defaults remain unchanged.
Explicit CLI arguments bypass the whole local block; the same parser and QC
checks apply to both modes.

### Command line

From the repository root, replace the example paths and choose the correct age
units. The example assumes both files already contain age in years and each
recording ID represents an independent participant. Do not use the latter flag
if repeated visits or related individuals need grouping.

```bash
python -m src.run_validation_00_protocol \
    --hcp-dir /path/to/HCP-A \
    --oasis-dir /path/to/OASIS3 \
    --hcp-age-unit years \
    --oasis-age-unit years \
    --assume-independent-ids
```

If repeated sessions or related subjects exist, add a group column to the
trusted metadata CSV (preserve row order and other columns). A group must
contain all connected related/repeated recordings. For example, replace the
independence flag with:

```bash
--hcp-group-column FamilyID --oasis-group-column ParticipantID
```

The script allocates groups independently per cohort, using median age in
10-year bins with a fixed seed and largest-remainder allocation. Target test
fraction is 30% of groups (rounded), not necessarily 30% of recordings. Age
stratification is approximate, particularly for sparse bins; inspect the
reported split balance. No gender stratification is imposed, but gender
counts are reported. Change the split only for prespecified design reasons,
before inspecting model results, rather than retrying to improve results.

Defaults: HCP TR=0.8 s, OASIS TR=2.2 s, common target TR=2.2 s, 278 ROIs,
primary K=7, seed=188, 3 starts, 10 seed repeats, 10 split-half repeats,
2000 bootstrap samples. Existing experiment config supplies threshold/K
grids, preprocessing and model fit settings; the protocol's common physical
support overrides cohort TR/downsampling settings for future validation
adapters. Adjust defaults with CLI options; 00 itself does no training.
The shorter scan determines common support using N*TR and a floor to the target
sample count. Later adapters must crop after resampling and before smoothing,
then align the first-difference support. These steps are recorded, not run by 00.
Actual ROI ordering cannot be inferred from numeric arrays; confirm the common
atlas/order manually using --confirm-roi-order and optionally
--roi-order-file /path/to/Mapping.xlsx.

## Outputs (new run directory only)

- protocol.json: frozen split hash, input/config/code hashes, candidate grids,
  proposed evaluation rules, sampling settings, seeds, simulation policy,
  pending decisions and protocol status.
- subject_splits.csv: cohort, original array index, recording ID, group ID,
  development/test/excluded assignment and exclusion reason. Downstream
  scripts must use this exact manifest rather than independently recreating
  splits.
- dataset_qc.csv: shapes, source TR, input hashes, verification and exclusions.
- subject_qc.csv: per-recording QC; no age/gender outcomes in the split manifest.
- split_balance.csv: descriptive age and gender statistics for each split.

Default path: validation_results/00_protocol/<timestamp>/ (ignored by Git).
Never commit individual participant data or split CSVs. A named --output must
not already exist. Outputs are published together after successful checks.

## Protocol status and simulation policy

The split is frozen once written, even if the decision criteria are pending.
By default 06 is **deferred**: it is not required for dataset QC, splitting or
development-stage reliability experiments. Before final parameter lock decide
whether to require 06 or omit it, and document the limitation if omitted.
Without simulation we cannot establish recovery of known latent truth; real
data stability and cross-cohort reproducibility alone support a narrower
claim. Do not retroactively label an omitted test as passed.

Default status is criteria_pending because non-inferiority and match-quality
bounds have not yet been agreed. The protocol records provisional common
histogram/Hellinger and matching rules; these are not universally validated
standards. Review the split balance and protocol before training. To confirm
the protocol, provide --confirm-criteria, --confirm-roi-order, explicit
--reliability-margin, --min-matched-similarity, --min-match-coverage,
--min-specificity, and a resolved --simulation-policy required/omitted.
If required, also set --simulation-ari-margin. No arbitrary numerical margin
is assumed. Create a new protocol directory with the same input, split seed
and split settings, check that subject_splits_sha256 is unchanged, and freeze
before examining the relevant results. Criteria can be reviewed during design
but cannot be optimized on the reserved subjects.

Both cohorts have been explored previously. These reserved participants
provide internal confirmation, not untouched external replication.

## Test

```bash
python -m unittest discover -s tests -p test_validation_00_protocol.py
```
