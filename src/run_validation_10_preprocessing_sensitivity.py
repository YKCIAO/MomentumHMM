"""Validation 10_preprocessing_sensitivity: Are results sensitive to TR, duration, smoothing and feature normalization?

Status: PLANNED — no experiment implemented.
Dependencies: 00, 05.
Design: Vary one preprocessing factor at a time around locked settings; compare matched physical scan duration, common TR, smoothing and difference handling; use seconds and normalized visit rates. Record data losses and re-fit under each condition without choosing on age.
Planned outputs: preprocessing_manifest.csv; state_similarity.csv; metric_sensitivity.csv.
Output namespace: validation_results/10_preprocessing_sensitivity/ (separate from main training).
"""

def main():
    raise NotImplementedError("Validation 10_preprocessing_sensitivity is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
