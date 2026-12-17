"""Validation 09_external_replication: Do locked models improve cross-cohort reproducibility on reserved subjects?

Status: PLANNED — no experiment implemented.
Dependencies: 00, 01, 08.
Design: Fit each family independently on each cohort development subjects using locked settings (or reuse exactly those fits); freeze development state-pair correspondence from 07. Decode each cohort's own reserved subjects without refitting or rematching; score common profiles using 01 and the locked pairs. Compare paired Gaussian controls using specificity, matched similarity, valid matched-state count, coverage, null and grouped confidence intervals. Report weak/unmatched states; age/ROI mapping are not tuning objectives. Previously explored cohorts provide internal confirmation only; an untouched third cohort is needed for prospective external confirmation.
Planned outputs: cohort_model_manifest.csv; state_matches.csv; cross_cohort_test_metrics.csv; paired_differences.csv; replication_uncertainty.csv.
Output namespace: validation_results/09_external_replication/ (separate from main training).
"""


def main():
    raise NotImplementedError("Validation 09_external_replication is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
