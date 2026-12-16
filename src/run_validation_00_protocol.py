"""Validation 00_protocol: Freeze the validation protocol before any new analysis.

Status: PLANNED — no experiment implemented.
Dependencies: none.
Design: Declare paired model families, cohort roles and subject-grouped development/test splits (including repeated sessions/related participants), fixed seeds, common physical TR/duration/ROI order, candidate grid (primary K=7), fit budget, common profile estimator/matching/statistical rules, non-inferiority margins and minimum viable-state criteria before inspecting outcomes. Age is reserved for 12 (age strata may be used for splitting). Both cohorts have been explored previously: reserved splits are internal confirmation, not untouched external replication.
Planned outputs: protocol.json; subject_splits.csv; dataset_qc.csv.
Output namespace: validation_results/00_protocol/ (separate from main training).
"""


def main():
    raise NotImplementedError("Validation 00_protocol is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
