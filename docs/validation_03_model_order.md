# Validation 03 — Model order and latent-state viability

## Question

Does the chosen latent state count produce used, distinguishable and temporally
meaningful states on real recordings? This is the first real HMM fitting
experiment, not selection of the best threshold or proof of recovery.

## Run in PyCharm

Edit LOCAL_SETTINGS in src/run_validation_03_model_order.py, supplying both the
00 output directory and its corresponding 02 output directory. Set
dry_run=True first to see the exact model-fit budget and fold sizes without
preprocessing or fitting. Set dry_run=False to start, using an empty PyCharm
Parameters field. The default fit cap is 200; it is a guard on number of fits,
not a bound on elapsed time or memory.

For an initial fixed-K run use k_values=[7] (provided it belongs to the frozen
grid). You can also specify a subset of the frozen deviation and momentum
grids, or leave None to evaluate all. A partial grid is explicitly recorded
and is not a full sensitivity result. No threshold can be added outside 00/02.
The primary K is locked in 00; this script does not change it.

```bash
python src/run_validation_03_model_order.py --protocol-dir /path/to/00 \
  --threshold-dir /path/to/02 --k-values 7 --dry-run
```

With a single threshold pair, two cohorts, two folds and three starts, the
fixed-K run has 2 x 2 x (2+1) x 3 = 36 fits. The full five-K, 16-pair grid
would give 2 x 2 x 5 x (2+16) x 3 = 1080 fits. In both cases each fit can be
expensive on the real subject-ROI sequences. Start with fixed K; broaden the
grid separately if computationally feasible. Explicit CLI arguments bypass
local settings. The ROI order must be confirmed in 00 before real fitting.

To reduce the pilot budget, set `cohorts=["OASIS"]` or `cohorts=["HCP"]`
(or CLI `--cohorts OASIS`). Default None runs both. One selected cohort
halves the planned fits; e.g., three K values, one threshold pair, two folds
and one frozen start require 18 fits. The original two-cohort 00/02 files
remain valid; no protocol regeneration is necessary for cohort selection.
The selected cohort retains exactly the same inner folds as in a dual-cohort
run. Only the selected cohort signals are processed; the manifest marks
single-cohort results as partial, never joint evidence.

## Design

- Verify frozen protocol and split hashes and 02 assessment identity. Both
  cohorts must have the complete assessed grid. No descriptive threshold flag
  filters candidates automatically.
- Only development participants are processed. Frozen input hashes are checked
  (byte streaming may read the entire file, but no reserved features are
  extracted). Within each cohort, partition development groups into deterministic
  random CV folds; keep all recordings of a group together. This initial design
  uses two folds by default, not an age-stratified inner split. All candidate
  models use identical folds. The independent reserved set remains untouched.
- Cache pre-discretization deviation and momentum once per recording using 02's
  exact frozen preprocessing. Model observations preserve ROI/recording
  sequence boundaries. One cohort is cached at a time; arrays and HMM temporary
  allocations can still require substantial CPU/RAM. All candidate fits are
  sequential; threadpoolctl limits numerical library threads.
- Model families M1 (Gaussian deviation), M2 (Gaussian deviation+momentum), and
  M4 (MomentumHMM, nine-symbol deviation+momentum). M3 (categorical deviation)
  is reserved for the feature-ablation validation. Gaussian models are fitted
  once per K/fold/start, not repeated for each threshold.
- Use the existing core fitters and the frozen start seeds, iteration count,
  tolerance and Gaussian covariance settings. Select the best finite fit by
  training log likelihood only. Record each failed start, selected seed and
  convergence diagnostic. No validation-based restart selection.
- Score the fold-validation observations and Viterbi labels without refitting.
  Validation likelihood per observation can be compared over K ONLY for the
  same cohort/model family/encoding. Raw likelihoods across Gaussian and
  categorical observations (or different thresholds) are incomparable.
- Evaluate observed states, group-weighted FO, groups supporting each state,
  pooled dwell samples/seconds, short-MDT flag, visits and one-sample visit
  fraction; all temporal metrics respect subject-ROI boundaries. Use 01's
  common continuous state profiles to measure within-model state separation
  (1 minus pairwise Hellinger similarity). Unsupported pairs contribute zero
  to separation and coverage is reported explicitly. Pooled dwell episodes
  include recording-edge truncated episodes. No assumption of seven distinct
  physiological generators follows from these diagnostics.
- The minimum FO and short-MDT flags are the descriptive thresholds from 00.
  There is no automatic model/K/threshold acceptance test or weighted score.
  The scientific adequacy rules remain to be confirmed prospectively.

## Output

- model_order_manifest.json: grid, fit budget, fold and protocol provenance.
- fold_manifest.csv: development-only train/CV-validation membership.
- fit_starts.csv: all attempted fits, selected starts and failure diagnostics.
- cv_fold_metrics.csv: evaluation per cohort, candidate and fold, including
  failed fits and elapsed time.
- state_quality.csv: each successfully decoded validation state's diagnostics.
- model_order_summary.csv: fold-level descriptive summaries, success/convergence
  counts and no scientific decision. Averages are over successful evaluations,
  so interpret them with the failure counts.
- selected_models/*.npz: successful selected fit's numerical parameters
  (Gaussian covariance is stored in hmmlearn's public expanded format), common
  continuous validation profile, validity mask and within-model similarity.
  This is not a serialized executable model; later experiments must independently
  fit and persist their own model provenance.
- likelihood_curves/: one plot per cohort/family/encoding, not mixed likelihood axes.

Runs publish only after completion, never overwrite results. There is no resume
mechanism in this first implementation. Failed fits are logged and retained
in the denominator of fold/start counts; do not treat successful-only averages
as formal noninferiority evidence.

## Tests

```bash
python -m unittest discover -s tests -p 'test_validation_03_model_order.py' -v
```

The integration test uses a mock model to check control flow, output and leakage
guards, not HMM accuracy. A separate small real-fitter test runs when hmmlearn
is installed.
