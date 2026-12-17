"""Validation 05_split_half: Is within-cohort state reproducibility non-inferior to Gaussian HMM?

Status: PLANNED — no experiment implemented.
Dependencies: 00, 01, 02, 03, 04.
Design: Repeated disjoint subject-grouped splits separately in HCP-A and OASIS3 development sets; fit each half independently with paired splits for all families. Align with 01; report matched similarity, unmatched similarity, specificity, valid-state coverage, failure rates and subject-grouped uncertainty, not only successful matches. Apply the prespecified non-inferiority rule in both cohorts; a non-significant difference is not equivalence.
Planned outputs: split_manifest.csv; state_matches.csv; split_stability.csv; noninferiority_results.csv.
Output namespace: validation_results/05_split_half/ (separate from main training).
"""


def main():
    raise NotImplementedError("Validation 05_split_half is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
