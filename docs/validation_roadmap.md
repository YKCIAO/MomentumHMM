# MomentumHMM validation roadmap

**Status: Validation 00–03 implemented; Validation 06 pilot implemented but deferred.** Remaining validation entry points are scaffolds and intentionally raise NotImplementedError. See [Validation 00 protocol guide](validation_00_protocol.md). No scientific results or claims of superiority have been established. See [Validation 06 implementation and run guide](validation_06_simulation.md). Keep core preprocessing, HMM fitting, decoding, state metrics and mapping unchanged; implement validation adapters separately. Implemented entries retain their names and output namespaces. See [Validation 02 guide](validation_02_threshold.md). Pending entries are renumbered in dependency order; 06 remains an optional side experiment.

## Scientific question

Can MomentumHMM recover latent local BOLD dynamics without a material loss of state identification or within-cohort reliability relative to Gaussian HMM, while improving cross-cohort reproducibility? The target is a shared interpretable representation of local signal dynamics, not proof of discrete physiological generators. Age-related effects and ROI mapping provide biological validity evidence only after model selection, not ground truth or selection criteria.

- H1: within-cohort reliability is non-inferior to matched Gaussian controls; state recovery on known simulations is an additional validity hypothesis if 06 is required. Prespecify acceptable loss, uncertainty and viable-state gates (no claim of equivalence from a nonsignificant difference).
- H2: cross-cohort reproducibility is superior on reserved subjects, using an identical continuous state-profile metric and fixed development correspondence. Report failures, coverage and uncertainty; if either hypothesis fails, qualify the claim rather than selecting on test results.
- Biological application: after lock, evaluate replicable age associations and regional expression separately from matching.

## Model comparison

| Model | Input | Representation |
|---|---|---|
| M1 Gaussian HMM | Deviation | Continuous |
| M2 Gaussian HMM | Deviation + momentum | Continuous |
| M3 Categorical HMM | Deviation | Three symbols |
| M4 MomentumHMM | Deviation + momentum | Nine symbols |

Use the same subject-ROI sequence unit, continuous signal support, physical TR/duration, ROI order, primary K=7 and fair fit/selection budget. Compare M4 against M1 and M2 (M2 controls added feature information); M3 isolates discretization/trend effects. M3 needs a validation-only three-symbol fitter/adapter; the nine-symbol core fitter is not modified. Whole-brain Gaussian HMM is a distinct secondary comparison, not the matched primary baseline. K sensitivity is secondary. No raw likelihood comparison across observation spaces.

## Execution phases (numbered in dependency order)

| Phase | Entries | Decision |
|---|---|---|
| Protocol | 00 | Freeze splits, candidate grid, metrics, margins and rules |
| Common comparison adapter | 01 | Establish shared continuous profile metric and matching rules |
| Candidate characterization and validity | 02, 03 | Describe observation degeneration; assess latent-state viability |
| Within-cohort reliability | 04, 05 | Compare seed and participant stability in each development cohort against Gaussian |
| Optional synthetic recovery | 06 | Small-scale synthetic benchmark; apply gate only if required |
| Threshold optimization | 07, 08 | Evaluate eligible candidates on development cohorts only; select stable parameter region then lock |
| Final model comparison | 09, 10 | Reserved subjects, locked state pairs, ablations; held-out simulation if required |
| Biological evidence | 11 | Reserved age and regional associations, not tuning |
| Diagnostics/sensitivity | 12–17 | Prespecified secondary tests; never override primary locked result |

Recommended implementation order: 00 → 01 → 02 → 03 → 04 → 05 → 07 → 08 → 09 → 10 → 11; then 12–17 according to dependencies. Validation 06 is deferred by default and may be run independently before lock; 08 must resolve simulation policy as required or omitted. If omitted, report the narrower reliability/reproducibility claim and do not claim state-recovery non-inferiority. Development experiments may run in parallel where dependencies allow. The protocol is a prospective plan for subsequent analyses, not an assertion that the already explored HCP-A and OASIS3 cohorts are untouched.

## Entry points

| Entry (in src/) | Scientific question | Dependencies | Planned outputs |
|---|---|---|---|
| `run_validation_00_protocol.py` | Freeze the validation protocol before any new analysis. | none | protocol.json; subject_splits.csv; dataset_qc.csv; subject_qc.csv; split_balance.csv |
| `run_validation_01_common_state_profiles.py` | Can all model families be compared using the same continuous state representation? | 00 | profile_specification.json; state_profiles.npz; similarity_matrix.csv; state_matches.csv; profile_qc.csv; synthetic_checks.csv |
| `run_validation_02_threshold.py` | How do thresholds affect the symbolic observation space? | 00 | threshold_grid.csv; symbol_frequencies.csv; subject_quality.csv; roi_quality.csv; threshold_assessment.json; heatmaps |
| `run_validation_03_model_order.py` | How much latent complexity is supported without degeneration? | 00, 01, 02 | cv_fold_metrics.csv; model_order_summary.csv; state_quality.csv; fit_starts.csv; fold_manifest.csv; likelihood curves |
| `run_validation_04_seed_stability.py` | Are the states reliable under different initializations in each cohort? | 00, 01, 02, 03 | seed_runs.csv; state_matches.csv; stability_summary.csv; paired_differences.csv |
| `run_validation_05_split_half.py` | Is within-cohort state reproducibility non-inferior to Gaussian HMM? | 00, 01, 02, 03, 04 | split_manifest.csv; state_matches.csv; split_stability.csv; noninferiority_results.csv |
| `run_validation_06_simulation.py` | Can the candidate recover known dynamics without inventing evidence for discrete regimes? | 00, 02 | simulation_manifest.csv; recovery_metrics.csv; null_process_metrics.csv; validity_gate.csv |
| `run_validation_07_development_cross_cohort.py` | Which eligible threshold region improves development-cohort reproducibility relative to Gaussian? | 00, 01, 02, 03, 04, 05; 06 if required | development_cohort_manifest.csv; candidate_reproducibility.csv; state_matches.csv; threshold_region.csv; paired_uncertainty.csv |
| `run_validation_08_parameter_lock.py` | Which parameter region satisfies validity and reliability and improves cross-cohort reproducibility? | 00, 01, 02, 03, 04, 05, 07; 06 if required | selection_report.md; locked_specification.json; candidate_decisions.csv; parameter_region.csv |
| `run_validation_09_external_replication.py` | Do locked models improve cross-cohort reproducibility on reserved subjects? | 00, 01, 08 | cohort_model_manifest.csv; state_matches.csv; cross_cohort_test_metrics.csv; paired_differences.csv; replication_uncertainty.csv |
| `run_validation_10_feature_ablation.py` | What do momentum and symbolic encoding each add? | 00, 01, 08; 06 if required | baseline_manifest.csv; ablation_metrics.csv; matched_state_results.csv |
| `run_validation_11_age_associations.py` | Do locked, comparable dynamic states show independent biological evidence of aging? | 00, 08, 09 | age_models.csv; covariate_qc.csv; cohort_effects.csv; state_roi_replication.csv; forest plots |
| `run_validation_12_surrogate.py` | Can amplitude distributions or linear temporal structure explain the results? | 00, 08 | surrogate_qc.csv; null_metrics.csv; observed_vs_null.csv |
| `run_validation_13_temporal_assumptions.py` | Does feature overlap leave material temporal dependence not captured by the HMM? | 00, 08 | predictive_checks.csv; overlap_sensitivity.csv; alternative_model_metrics.csv |
| `run_validation_14_preprocessing_sensitivity.py` | Are results sensitive to TR, duration, smoothing and feature normalization? | 00, 08 | preprocessing_manifest.csv; state_similarity.csv; metric_sensitivity.csv |
| `run_validation_15_parameter_sensitivity.py` | Do locked scientific conclusions persist across neighboring K and thresholds? | 00, 01, 08, 09, 11 | sensitivity_grid.csv; state_correspondence.csv; age_robustness.csv; heatmaps |
| `run_validation_16_incremental_validity.py` | Does MomentumHMM add information beyond conventional temporal features? | 00, 08, 10, 11 | feature_sets.json; heldout_predictions.csv; incremental_metrics.csv |
| `run_validation_17_transition_sharing.py` | Does shared transition structure materially constrain regional or age-related results? (Optional) | 00, 08, 11 | transition_model_metrics.csv; state_metric_comparison.csv |

## Design details

### 00_protocol
**Implemented:** [run instructions](validation_00_protocol.md). Dataset/metadata identity checks, grouped age-stratified split, input fingerprints and protocol manifest; no fitting or simulation. Splits are frozen; criteria remain pending unless explicitly confirmed. Simulation policy defaults to deferred.

Declare paired model families, cohort roles and subject-grouped development/test splits (including repeated sessions/related participants), fixed seeds, common physical TR/duration/ROI order, candidate grid (primary K=7), fit budget, common profile estimator/matching/statistical rules, non-inferiority margins and minimum viable-state criteria before inspecting outcomes. Age is reserved for 11 (age strata may be used for splitting). Both cohorts have been explored previously: reserved splits are internal confirmation, not untouched external replication.

### 01_common_state_profiles
**Implemented (synthetic checks and reusable real-data adapter):** [run instructions](validation_01_common_state_profiles.md). The entry point runs synthetic checks only, without fitting models; downstream validation scripts supply decoded states and their sequence manifests. Build one reusable validation-only profile/matching adapter. Use aligned pre-discretization standardized deviation and momentum (x_std, dx_std) on identical subject-ROI/time support, regardless of observation family; verify sequence IDs/lengths/ROI order and preprocessing metadata. Primary candidate metric: state-conditional joint histogram on common development-defined bins and fixed smoothing with bounded Hellinger similarity (1 minus Hellinger distance). Freeze bins and hard/posterior assignment rule; aggregate by participant with prespecified weighting. Mean/variance moments are diagnostic; no age or ROI enrichment in matching. Fit Hungarian correspondence on development data only, report matched/off-diagonal contrast, valid coverage and weak/unmatched states under prespecified criteria. Treat insufficiently supported states as invalid, not silently exclude them from favorable averages. Validate identity, permutation, degeneracy and split leakage with unit tests.

### 02_threshold
**Implemented (descriptive):** [run instructions](validation_02_threshold.md). Sweep the frozen two-dimensional threshold grid on development recordings only. Report joint/marginal symbol frequencies, entropy, effective symbol count, dominant/central fractions, within-ROI switching, and exact collapse/coverage indicators at pooled, recording and local levels. No HMM fitting, threshold ranking, assumed ideal distribution, subjective cutoff, or automatic rejection. All candidates retained with descriptive flags; formal adequacy and stability decisions belong to later prespecified gates.

### 03_model_order
**Implemented (development-only, descriptive grouped CV):** [run instructions](validation_03_model_order.md). The PyCharm entry supports a budget-only preview and frozen-grid subsets; fit M1, M2 and M4, retain failed fits, and use 01 for within-model separation. No formal K or threshold lock here.

Primary comparison at fixed K=7 across matched subject-ROI models. Check state usage, fragmentation, distinctiveness, failures and model-order sensitivity (e.g. K=5–9). Evaluate held-out likelihood only within the same feature space and encoding using development splits; use training-only objective for starts. Use common validity criteria across families; no comparison of raw likelihood between encodings or families.

### 04_seed_stability
Independently refit candidate and Gaussian control models with identical paired seeds and fit budgets on development subjects. Align equal-K states using the development common-profile cost (01); use separate development evaluation data for reliability when feasible. Report all starts, failed fits, matched specificity, coverage and paired uncertainty; compare against prespecified Gaussian non-inferiority margin.

### 05_split_half
Repeated disjoint subject-grouped splits separately in HCP-A and OASIS3 development sets; fit each half independently with paired splits for all families. Align with 01; report matched similarity, unmatched similarity, specificity, valid-state coverage, failure rates and subject-grouped uncertainty, not only successful matches. Apply the prespecified non-inferiority rule in both cohorts; a non-significant difference is not equivalence.

### 06_simulation
**Implemented pilot:** [run instructions, assumptions and outputs](validation_06_simulation.md). The pilot can run before 00/02; a formal non-inferiority decision requires their predeclared criteria. The initial implementation includes Gaussian, AR, mixed and stationary null scenarios with paired noise, held-out simulation participants and the four model families. Direction-specific drift, resampling/HRF and locked-confirmation automation remain planned extensions.

Before parameter lock, simulate Gaussian mean/variance switching, switching local trends/autoregressive regimes, combined dynamics, and stationary continuous negative controls (no discrete ground truth). Vary noise, duration, sampling and state separability; use independent simulation development and held-out seeds/conditions; align truth to observed support after preprocessing (handle blurred transition boundaries explicitly). Compare Gaussian deviation-only, Gaussian deviation+momentum, categorical deviation-only, MomentumHMM. Primary ARI with prespecified non-inferiority margin and paired uncertainty, AMI/FO/dwell/transition recovery secondary; no ARI against fabricated labels for stationary controls. Report failures and limits; reserve independent simulation confirmation after lock.

### 07_development_cross_cohort
For each candidate independently fit on HCP-A and OASIS3 development subjects with matched baseline fit budgets. Use 01 continuous profiles, prespecified Hungarian and coverage gates; compare mean matched-minus-unmatched similarity and state coverage against Gaussian using paired resampling/null that reruns matching (not only label permutation). Apply prior real-data viability and reliability gates, plus simulation results only if required; deferred simulation does not block development; report complete candidate grid and stable neighborhoods, preserve proposed state-pair correspondence and fitted artifacts for 08/09. Do not access reserved subjects or age/ROI outcomes.

### 08_parameter_lock
Apply prespecified gates: informative encoding and viable distinct states, within-cohort reliability non-inferiority in both cohorts, plus synthetic recovery non-inferiority if 06 is required. Resolve a deferred simulation policy before lock; omitted simulation is not a pass and limits the claim. Only then optimize cross-cohort development specificity/coverage from 07 against Gaussian controls; favor a stable neighborhood over an isolated peak using predefined tie-breaks. Lock candidate and comparison specifications, preprocessing, profile grid, matching rules/pairs, splits and decision margins. Do not select by age or reserved-test outcomes. If no candidate passes, report no defensible selection.

### 09_external_replication
Fit each family independently on each cohort development subjects using locked settings (or reuse exactly those fits); freeze development state-pair correspondence from 07. Decode each cohort's own reserved subjects without refitting or rematching; score common profiles using 01 and the locked pairs. Compare paired Gaussian controls using specificity, matched similarity, valid matched-state count, coverage, null and grouped confidence intervals. Report weak/unmatched states; age/ROI mapping are not tuning objectives. Previously explored cohorts provide internal confirmation only; an untouched third cohort is needed for prospective external confirmation.

### 10_feature_ablation
Matched 2x2: Gaussian deviation-only, Gaussian deviation+momentum, categorical deviation-only, categorical deviation+momentum. Identical subject-ROI sequence support, K and comparable train/selection budget; validate three-symbol categorical control in validation adapter only (core nine-symbol fitter unchanged). Evaluate locked models on common outcomes and held-out simulations if required; no raw likelihood comparison across observation spaces. Direct symbolic statistics and whole-brain Gaussian are secondary, distinct targets.

### 11_age_associations
After lock and reserved-state matching, examine FO/MDT/Visits age effects and ROI mapping on reserved subjects with common age support, effect sizes, confidence intervals, available sex/motion/site covariates and multiplicity correction. Reproduce direction and magnitude across cohorts; no selecting thresholds or rematching states using age or ROI results. Treat unvisited MDT as missing, FO as compositional and FO/MDT/Visits dependence explicitly; independent literature evidence is supportive, not ground truth. Report discordances and cross-sectional limitations.

### 12_surrogate
Generate subject/ROI-level shuffled, phase-randomized and IAAFT surrogates at declared preprocessing stage; regenerate deviation and momentum. Use independently refitted models and frozen-model decoding on held-out participants. Verify null preservation, report repeated-null distributions and age effects only after lock; cross-ROI dependence is not preserved by independent ROI randomization.

### 13_temporal_assumptions
Use held-out predictive checks for symbol bigrams, lag dependence and dwell distributions; compare simulated HMM observations with observed sequences. Compare nonoverlapping feature construction and optional autoregressive categorical/continuous models with matched observation support where feasible; distinguish model adequacy from biological mechanism.

### 14_preprocessing_sensitivity
Vary one preprocessing factor at a time around locked settings; compare matched physical scan duration, common TR, smoothing and difference handling; use seconds and normalized visit rates. Record data losses and re-fit under each condition without choosing on age.

### 15_parameter_sensitivity
Prespecified local-grid sensitivity, not reselection. Report neighboring parameters including failed/contradictory results. Distinguish development stability region (07) from reserved sensitivity analyses; do not override the locked primary specification. For unequal K permit partial matches and split/merge descriptions; compare common profiles and separate age/ROI evidence with uncertainty.

### 16_incremental_validity
Compare ACF, spectral power, ALFF and direct symbolic metrics against models including HMM features using nested subject-grouped CV and matched covariates; report held-out incremental prediction and uncertainty, not in-sample improvement; assess independent cohort transfer where feasible.

### 17_transition_sharing
Hold emission definitions fixed; compare shared, network-specific and ROI-specific transitions under regularization and held-out subject validation. Distinguish empirical decoded transitions from fitted transition parameters; assess effects on occupancy/dwell/age estimates. No changes to main HMM by default.

## Shared implementation contracts (planned)

- Reuse `src/pipeline/preprocessing_pipeline.py::build_symbolic_representation` and `src/hmm/gaussian_runner.py::preprocess_continuous_data` / `build_gaussian_observations`. Core tests already check matching continuous preprocessing. Validate alignment of x_std/dx_std, lengths, subject and ROI indices before profile extraction.
- Reuse `src/hmm/model.py::fit_categorical_hmm` / `fit_gaussian_hmm`, `src/hmm/decode.py::decode_hmm` / `split_sequence_by_lengths`, and `src/hmm/metrics.py::compute_subject_level_metrics`. Validation adapters must fit on development subsets only and persist fitted parameters/models plus provenance; decode reserved subjects using the locked models without rerunning the full-cohort production runners. Verify saved/reloaded prediction equivalence, especially Gaussian covariance shape. The existing production runners already save state sequences, model parameters and sequence IDs; final validation cannot simply reuse fits trained on all subjects.
- Primary state profiles use pre-discretization deviation/momentum joint distributions on one fixed development-defined grid. Proposed similarity S = 1 - Hellinger distance (range 0–1) for normalized distributions. Proposed specificity = mean matched S minus mean unmatched S on equal-K pairs. Prespecify viable-state coverage and how invalid states enter denominators; report coverage/absolute matched similarity too, so state collapse cannot win by contrast alone. Nulls and grouped bootstrap must account for optimization/matching on development data; final tests retain the locked pairs. Fixed similarity and margins are proposals to operationalize in 00, not validated universal standards.
- Split by participant (group repeat sessions and related participants where applicable); paired resampling by participant, not time point or ROI. Both cohorts have been explored; a reserved split is internal confirmation, and a new untouched cohort would be needed for genuinely prospective external confirmation. Fit preprocessing parameters on development data if learned across participants; prescribed per-recording transformations must be identical across families. Do not select based on age, regional overlap, test results or post-hoc changes to the protocol.
- Persist run IDs, config and input hashes, code version, seeds, participant/ROI IDs and grouping, model family, sequence lengths, observed support, effective TR, all failed fits, metric definitions, fitted artifacts and pair IDs. Use validation_results/<entry>/ with non-overwriting run IDs, separate from existing production outputs.
- Existing production score config already has age_weight=0 on this branch. Production score/ranking is not the final validation selection rule, even when age weight is zero. Keep age association results quarantined until after lock.
- Compare likelihood only within identical observation spaces; use common profile and recovery metrics across model families. Equal K permits one-to-one matching (with weak/unmatched states reported); unequal K needs partial matching/split-merge analysis. Report all candidates, coverage, effect sizes and confidence intervals.
- No changes to the primary training API are planned. If later tests reveal a missing capability, prefer small validation-only adapter or an explicitly reviewed backward-compatible change. No automatic refactor of core algorithm or configuration is included.
