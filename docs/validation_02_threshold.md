# Validation 02 — Threshold characterization

## Scientific question

How does the independent deviation/momentum threshold grid affect the symbolic
observation space? This is a descriptive assessment, not an optimal-threshold
search. Uniform symbol frequencies or maximum entropy are not biological targets.
High entropy does not establish hidden-state validity; low entropy is not in
itself a failure. No HMM is fitted and no age associations are computed.

## Run

### PyCharm Run/Debug

Set `LOCAL_SETTINGS["protocol_dir"]` at the top of
`src/run_validation_02_threshold.py` to the actual 00 output directory. Set
`output` only if a specific new results directory is desired; `local_details`
controls optional compressed detail export. Run/debug with an empty Parameters
field. Explicit CLI arguments bypass the whole local block. The frozen protocol
remains the only threshold/preprocessing source.

### Command line

From the repository root, after running Validation 00:

```bash
python src/run_validation_02_threshold.py --protocol-dir validation_results/00_protocol/<run_id>
```

Optional: `--output validation_results/02_threshold/my_run` (must not exist);
`--local-details` to export full compressed recording-by-ROI statistics.
Requires NumPy, pandas, SciPy and matplotlib, in addition to the repository modules.

The cohort directories, source and target TR, common sample support, preprocessing
and candidate threshold grids come from protocol.json; no overrides are provided.
The script verifies fingerprints for subject_splits.csv, timeseries.npy and
metadata.csv, then only processes the development recordings. Fingerprinting
reads file bytes including the reserve, but no reserve observations are loaded
for feature extraction or metrics. The input files are never modified.
The cohort directories must remain accessible at the paths frozen in 00.

For the current defaults (0.7, 0.9, 1.1, 1.3 independently for each threshold),
there are 16 combinations x 2 cohorts = 32 assessments and **0 HMM fits**.
Each development recording is resampled, cropped to common support before
smoothing, standardized and differenced once, using core functions; then
thresholded with each candidate. A preprocessing failure after initial raw QC
stops the run instead of silently removing the recording. The input array is
memory-mapped, and only compact local metric arrays for one cohort are retained.

## Metrics

Coding follows the existing mapping: category = (deviation + 1) * 3 +
(momentum + 1), with sign codes -1, 0 and 1; category 4 means neutral/neutral.
Threshold boundaries are included in the neutral category.

- Frequencies: counts and proportions of all 9 symbols as well as both
  3-category marginal distributions (including zero counts).
- Normalized Shannon entropy: -sum(p log p)/log(9), range 0–1.
- Effective symbols: exp(-sum(p log p)), range 1–9.
- Dominant/center fraction: largest symbol proportion / symbol 4 proportion.
- Observed symbols: count with nonzero occurrences, from 1 to 9.
- Switching rate: changed adjacent symbols divided by eligible adjacent pairs,
  strictly within each recording and ROI. This is not a hidden-state transition rate.
- Single symbol, deviation constant, momentum constant: exact observed collapse
  indicators. At local level the mean of an indicator is the fraction of
  recording-ROI sequences with that property. A pooled single-symbol flag
  indicates complete observed collapse of that candidate in that cohort.
- Missing joint categories: number of absent categories in the pooled cohort.
  A missing category alone is not evidence of failure.
- Local and recording means and 5th/50th/95th percentiles reveal heterogeneity that
  may be hidden by high pooled entropy. These are descriptive statistics, not
  independent-sample inference or confidence intervals. Recordings (not
  independent participant groups) have equal weight for these summaries.

## Outputs

| File | Meaning |
|---|---|
| threshold_grid.csv | One row per cohort/threshold pair: pooled metrics and distributions of recording/local metrics; exact collapse flags |
| symbol_frequencies.csv | All joint and marginal counts and proportions |
| subject_quality.csv | Recording-level pooled metrics and within-recording ROI means |
| roi_quality.csv | Per-ROI distribution across development recordings |
| subject_roi_quality.csv.gz | Optional full local metrics and symbol counts, zero-based ROI and array indices |
| threshold_heatmaps_HCP.png / threshold_heatmaps_OASIS.png | Comparable heatmaps on fixed metric scales |
| threshold_assessment.json | Full grid with collapse flags, input/protocol provenance and explicit not_assessed decision for every candidate |

Output is published only on successful completion, in a new run directory.
No subjective cutoffs, ranking, score, or admissible-threshold list are generated.
Local constant/missing-symbol rates are reported without a universal cutoff;
finite observation length alone can contribute to sparsity. All candidates retained,
including flagged ones. A later prospective decision rule may exclude objectively
degenerate encodings; do not treat this report as evidence of state recovery or
choose the most uniform distribution. Validation 04–05 assess state stability,
07 compares development cohorts, and 08 locks parameters under agreed criteria.
The reserved subjects must not be used for selection.

## Tests

```bash
python -m unittest discover -s tests -p 'test_validation_02_threshold.py' -v
```
