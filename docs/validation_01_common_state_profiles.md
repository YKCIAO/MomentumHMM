# Validation 01 — common continuous state profiles

## Question

How can Gaussian and categorical models, including different thresholds, be
compared in a single observation space? This module is a validation-only
postprocessing adapter. It neither fits HMMs nor demonstrates model superiority.

## Run (PyCharm or CLI)

Edit LOCAL_SETTINGS in src/run_validation_01_common_state_profiles.py.
Set protocol_dir to the actual Validation 00 output directory to reuse its
frozen grid; None uses the proposed default grid (16 x 16, [-4,4] on both axes,
1e-8 probability smoothing). Run/Debug with an empty Parameters field.

```bash
python src/run_validation_01_common_state_profiles.py --protocol-dir validation_results/00_protocol/MY_RUN
```

The entry point **only runs synthetic checks**, even if a real protocol is
provided; it reads the profile-grid specification, not the real signal files.
No real recordings or model fits are needed. Output must be a new directory;
the default is a timestamped validation_results/01_common_state_profiles run.
Explicit CLI arguments bypass all local settings.

## Reusable API

Module: src.validation.common_state_profiles.

- build_common_state_profiles: synthetic-array adapter. Inputs x_std and dx_std
  shaped [recording, ROI, time], flat integer state labels, actual recording
  IDs for features and decoded sequences, decoded ROI indices and lengths,
  group IDs and K. Synthetic use only.
- build_profiles_from_protocol: real-data adapter. Accepts the frozen 00
  directory, cohort, split role, actual recording IDs, decoder sequence
  recording IDs, ROI indices, lengths and flat Viterbi labels. It checks the
  frozen split fingerprint and input array/metadata identity via 02's adapter,
  requires confirmed ROI order, verifies exact recording-major/ROI-major
  alignment (including all eligible recordings of selected groups), and
  recomputes continuous features once per selected recording via 02's frozen
  resampling/cropping/standardization routine. No preprocessing override.
  It cannot independently verify which training data produced external labels;
  later fitting scripts must persist their model, decode and preprocessing
  provenance and supply labels from identical support. If an HMM returns local
  integer recording indices, map those indices to actual recording IDs first.
- compute_state_similarity: pairwise Hellinger similarity matrix. Unsupported
  profiles are NaN, not valid zero-similarity states.
- match_states: Hungarian one-to-one pairing with equal K on development
  profiles (or synthetic profiles) only. Invalid states remain as explicit
  invalid matches. Does not decide adequacy.
- evaluate_fixed_matches: score a full previously locked pairing without
  optimizing again; use on reserved/test profiles. Later validation must store
  and verify the actual locked development pairing and associated model IDs.

Example of real-data integration (after a later script fits/decodes a model):

```python
from src.validation.common_state_profiles import build_profiles_from_protocol, match_states
# State labels and sequence manifests come from the future fitting adapter.
# Actual IDs must match their array order, not arbitrary local integers.
profiles = build_profiles_from_protocol(
    protocol_dir, "HCP", "development", state_sequence,
    recording_ids=recording_ids,
    sequence_recording_ids=sequence_recording_ids,
    sequence_roi_ids=sequence_roi_ids, lengths=lengths, n_states=7
)
```

Each state is represented by a 2D joint histogram of continuous deviation and
momentum on identical bins. Observations outside the fixed grid are clipped to
edge bins, with the clipped fraction reported per state. Histograms are pooled
across a participant/family group before normalization, then averaged equally
over groups that visited that state. Nonvisiting groups do not contribute a
fabricated conditional distribution; group coverage and mean group FO are
reported separately. A fixed probability floor is added after averaging then
renormalized, not to unsupported states. Pooled continuous means/SD are
diagnostics and not matching features.

Support defaults require at least one observation and one supporting group, a
mathematical minimum only. Additional minimum observations/groups and minimum
pair similarity can be supplied prospectively by later validation code;
the synthetic entry point does not define scientific thresholds. The real
adapter checks frozen cohort/split support but Model training, split-half
disjointness across separate profiles, matched fit budgets and locked pair
provenance remain responsibilities of later experiments.

Similarity is 1 minus Hellinger distance. Exact disjoint distributions yield
0 with zero smoothing, approximately 0 with positive smoothing. Report mean
matched and off-diagonal similarity, specificity (matched minus unmatched),
valid pair coverage and optionally weak/strong coverage using an explicitly
supplied minimum similarity. Scores use the full K or K*(K-1) denominator with
zero contribution from invalid pairs; NaN in the raw matrix identifies
invalid/unavailable similarities. Specificity alone can be misleading if
coverage is low. No formal ranking, acceptance or model superiority decision.

## Outputs (synthetic only)

- profile_specification.json: grid, smoothing, support minima, protocol hash,
  assignment rules and provenance.
- state_profiles.npz: four example profile sets, shared edges and valid masks.
- similarity_matrix.csv: complete state-to-state matrices for each check.
- state_matches.csv: selected matches including invalid pair flags.
- profile_qc.csv: occupancy, observations, groups, pooled moments, tail fraction.
- synthetic_checks.csv: identity, known permutation, collapsed-state, and
  indistinct-state checks and match summaries.

All four synthetic checks must pass before any run is published. This verifies
implementation logic, not the biological interpretation or state identification
performance of either model. Validation 06 is the separate synthetic recovery
benchmark.

## Tests

```bash
python -m unittest discover -s tests -p 'test_validation_01_common_state_profiles.py' -v
```
