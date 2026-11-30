"""Validation 14_incremental_validity: Does MomentumHMM add information beyond conventional temporal features?

Status: PLANNED — no experiment implemented.
Dependencies: 00, 05, 07, 12.
Design: Compare ACF, spectral power, ALFF and direct symbolic metrics against models including HMM features using nested subject-grouped CV and matched covariates; report held-out incremental prediction and uncertainty, not in-sample improvement; assess independent cohort transfer where feasible.
Planned outputs: feature_sets.json; heldout_predictions.csv; incremental_metrics.csv.
Output namespace: validation_results/14_incremental_validity/ (separate from main training).
"""

def main():
    raise NotImplementedError("Validation 14_incremental_validity is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
