# MomentumHMM validation roadmap

Status: scaffold only. All entry points intentionally raise NotImplementedError.
The core training code is unchanged. Implement and test each entry separately.

Research target: interpretable local BOLD dynamic representations based on relative deviation and temporal momentum, their regional expression, and age associations. This is not a claim of discrete physiological generators.

## Entry points

| Entry (in src/) | Scientific question | Dependencies | Planned outputs |
|---|---|---|---|
| `run_validation_00_protocol.py` | Freeze discovery/validation protocol and subject-level splits. | none | protocol.json; subject_splits.csv; dataset_qc.csv |
| `run_validation_01_threshold.py` | Which deviation/momentum thresholds yield informative, non-degenerate observations? | 00 | threshold_grid.csv; symbol_frequencies.csv; admissible_thresholds.json; threshold heatmaps |
| `run_validation_02_model_order.py` | How much latent complexity is supported by held-out data? | 00, 01 | cv_fold_metrics.csv; model_order_summary.csv; state_quality.csv; likelihood curves |
| `run_validation_03_seed_stability.py` | Are inferred states robust to EM initialization? | 00, 02 | seed_runs.csv; state_matches.csv; stability_summary.csv |
| `run_validation_04_split_half.py` | Are states reproducible across independent samples of participants? | 00, 02, 03 | split_manifest.csv; state_matches.csv; split_stability.csv |
| `run_validation_05_parameter_lock.py` | Which specification is defensible without selecting on aging outcomes? | 01, 02, 03, 04 | selection_report.md; locked_specification.json; candidate_decisions.csv |
| `run_validation_06_simulation.py` | Can the pipeline recover known dynamics, and what does it infer from continuous processes without discrete regimes? | 00, 05 | simulation_manifest.csv; recovery_metrics.csv; null_process_metrics.csv |
| `run_validation_07_feature_ablation.py` | What do momentum, symbolic encoding and HMM each add? | 00, 05 | baseline_manifest.csv; ablation_metrics.csv; matched_state_results.csv |
| `run_validation_08_surrogate.py` | Can amplitude distributions or linear temporal structure explain the results? | 00, 05 | surrogate_qc.csv; null_metrics.csv; observed_vs_null.csv |
| `run_validation_09_temporal_assumptions.py` | Does feature overlap leave material temporal dependence not captured by the HMM? | 00, 05 | predictive_checks.csv; overlap_sensitivity.csv; alternative_model_metrics.csv |
| `run_validation_10_preprocessing_sensitivity.py` | Are results sensitive to TR, duration, smoothing and feature normalization? | 00, 05 | preprocessing_manifest.csv; state_similarity.csv; metric_sensitivity.csv |
| `run_validation_11_external_replication.py` | Do independently fitted cohorts express comparable local states? | 00, 05 | cohort_model_manifest.csv; state_matches.csv; spatial_replication.csv; replication_uncertainty.csv |
| `run_validation_12_age_associations.py` | Are temporal metrics associated with age after accounting for confounds and multiplicity? | 00, 05, 11 | age_models.csv; covariate_qc.csv; cohort_effects.csv; forest plots |
| `run_validation_13_parameter_sensitivity.py` | Do scientific conclusions persist across neighboring K and threshold settings? | 05, 11, 12 | sensitivity_grid.csv; state_correspondence.csv; age_robustness.csv; heatmaps |
| `run_validation_14_incremental_validity.py` | Does MomentumHMM add information beyond conventional temporal features? | 00, 05, 07, 12 | feature_sets.json; heldout_predictions.csv; incremental_metrics.csv |
| `run_validation_15_transition_sharing.py` | Does shared transition structure materially constrain regional or age-related results? (Optional) | 00, 05, 12 | transition_model_metrics.csv; state_metric_comparison.csv |

## Design details

### 00_protocol
Define cohort roles, participant grouping (including repeated sessions), QC, age units, candidate grid, seeds, metrics, matching rule and decision criteria before analysis. Record previous exploratory use of OASIS3; it is not an untouched holdout.

### 01_threshold
On discovery training subjects only, sweep the two thresholds independently. Report symbol frequencies, normalized entropy, effective symbol count, rare-symbol coverage, occupancy distributions and transition/switching summaries by subject/ROI. Do not maximize entropy alone or compare raw categorical likelihood across different encodings.

### 02_model_order
For each admissible encoding, fit candidate K on subject-grouped training folds with multiple starts selected using training objective only. Evaluate marginal held-out log likelihood per observation within the same encoding, uncertainty by subject, incremental gains, state usage, emission distinguishability and fragmentation. Evaluate Gaussian families separately; no raw likelihood comparison across observation spaces.

### 03_seed_stability
Repeated independent starts for candidate specifications; retain failed fits, align equal-K states using prespecified emission-based costs, assess spatial occupancy and temporal metrics separately on common held-out subjects; report median, worst-state and uncertainty, not just best seed.

### 04_split_half
Repeated disjoint subject-grouped splits within discovery cohort; independent fits, equal-K matching; report emission and ROI occupancy reproducibility, uncertainty and unmatched/weak states; no age information in matching.

### 05_parameter_lock
Apply predefined non-degeneracy, held-out fit plateau/uncertainty, seed and sample stability, parsimony rules. Thresholds judged using representation adequacy and comparable stability measures, not raw likelihood across encodings. Record alternatives, exclusions and unresolved ambiguity; freeze model selection, no automatic override based on age or external outcomes.

### 06_simulation
Simulate known switching local dynamics with known labels/dwell times, and stationary AR/oscillatory controls without switches. Apply preprocessing and encoding; assess state recovery with permutation-invariant metrics, dwell bias, transition recovery where identifiable and false mechanistic interpretations.

### 07_feature_ablation
Compare deviation-only vs deviation+momentum, direct symbol statistics vs categorical HMM, matched continuous Gaussian HMM (diag/full), optionally whole-brain Gaussian as a distinct target. Match subjects, TR and observation support; tune model order within family on discovery data only; compare common outcomes, not raw likelihood or separately normalized scores.

### 08_surrogate
Generate subject/ROI-level shuffled, phase-randomized and IAAFT surrogates at declared preprocessing stage; regenerate deviation and momentum. Use independently refitted models and frozen-model decoding on held-out participants. Verify null preservation, report repeated-null distributions and age effects only after lock; cross-ROI dependence is not preserved by independent ROI randomization.

### 09_temporal_assumptions
Use held-out predictive checks for symbol bigrams, lag dependence and dwell distributions; compare simulated HMM observations with observed sequences. Compare nonoverlapping feature construction and optional autoregressive categorical/continuous models with matched observation support where feasible; distinguish model adequacy from biological mechanism.

### 10_preprocessing_sensitivity
Vary one preprocessing factor at a time around locked settings; compare matched physical scan duration, common TR, smoothing and difference handling; use seconds and normalized visit rates. Record data losses and re-fit under each condition without choosing on age.

### 11_external_replication
Apply locked specification to HCP-A and OASIS3; fit independently, align by prespecified emission cost, evaluate ROI occupancy separately and report weak/unmatched states and null/subject bootstrap uncertainty. Compare common age support. Prior exploratory OASIS3 exposure limits claims of untouched validation.

### 12_age_associations
Use locked models and subject-level metrics; report effect estimates, confidence intervals, multiplicity correction, available motion/sex/site covariates, age range and nonlinear sensitivity. Handle unvisited MDT as missing, FO as compositional and FO/MDT/Visits dependence explicitly. Replicate direction and magnitude across cohorts; distinguish cross-sectional association from longitudinal change.

### 13_parameter_sensitivity
Use prespecified local grid without reselection. Refit and compare emissions/occupancy and age effect estimates with uncertainty; for unequal K permit partial matches and split/merge descriptions rather than forced one-to-one matching. Report all settings, including failed and contradictory results.

### 14_incremental_validity
Compare ACF, spectral power, ALFF and direct symbolic metrics against models including HMM features using nested subject-grouped CV and matched covariates; report held-out incremental prediction and uncertainty, not in-sample improvement; assess independent cohort transfer where feasible.

### 15_transition_sharing
Hold emission definitions fixed; compare shared, network-specific and ROI-specific transitions under regularization and held-out subject validation. Distinguish empirical decoded transitions from fitted transition parameters; assess effects on occupancy/dwell/age estimates. No changes to main HMM by default.


## Shared contracts (planned, not implemented)

- Use existing core-validation preprocessing, separate subject–ROI sequences and saved model metadata; do not duplicate or silently change the primary pipeline.
- Persist run IDs, dataset and config hashes, code version, seeds, subject IDs/splits, model family, observation support, effective TR, failures and metric definitions. Each experiment writes to its own output root; do not overwrite existing results.
- All subject-level resampling and validation must keep repeated sessions/related individuals grouped where applicable. Do not use age outcomes to select parameters or align states.
- Compare categorical likelihood only within identical encodings and continuous likelihood only within identical feature spaces. No cross-family min-max score comparisons.
- State alignment must be prespecified and independent of the outcome evaluated. Equal K permits one-to-one matching; unequal K requires explicit partial correspondence/split-merge analysis.
- Report confidence intervals and failed fits, not only successful runs. A failure to reject a null does not prove equivalence. Define acceptance rules before inspecting outcomes.
- HCP-A discovery and OASIS3 replication are proposed roles; OASIS3 has already been explored, so a new untouched cohort or reserved data would be needed for a truly prospective independent confirmation.
- Implementation order: 00–05 first; 06–10 can be developed after locking; 11–14 address application/replication; 15 is optional. No experiment result is implied by this scaffold.
