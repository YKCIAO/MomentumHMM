"""Validation 08_surrogate: Can amplitude distributions or linear temporal structure explain the results?

Status: PLANNED — no experiment implemented.
Dependencies: 00, 05.
Design: Generate subject/ROI-level shuffled, phase-randomized and IAAFT surrogates at declared preprocessing stage; regenerate deviation and momentum. Use independently refitted models and frozen-model decoding on held-out participants. Verify null preservation, report repeated-null distributions and age effects only after lock; cross-ROI dependence is not preserved by independent ROI randomization.
Planned outputs: surrogate_qc.csv; null_metrics.csv; observed_vs_null.csv.
Output namespace: validation_results/08_surrogate/ (separate from main training).
"""

def main():
    raise NotImplementedError("Validation 08_surrogate is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
