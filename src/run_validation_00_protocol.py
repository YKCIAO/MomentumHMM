"""Validation 00_protocol: Freeze discovery/validation protocol and subject-level splits.

Status: PLANNED — no experiment implemented.
Dependencies: none.
Design: Define cohort roles, participant grouping (including repeated sessions), QC, age units, candidate grid, seeds, metrics, matching rule and decision criteria before analysis. Record previous exploratory use of OASIS3; it is not an untouched holdout.
Planned outputs: protocol.json; subject_splits.csv; dataset_qc.csv.
Output namespace: validation_results/00_protocol/ (separate from main training).
"""

def main():
    raise NotImplementedError("Validation 00_protocol is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
