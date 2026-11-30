"""Validation 07_feature_ablation: What do momentum, symbolic encoding and HMM each add?

Status: PLANNED — no experiment implemented.
Dependencies: 00, 05.
Design: Compare deviation-only vs deviation+momentum, direct symbol statistics vs categorical HMM, matched continuous Gaussian HMM (diag/full), optionally whole-brain Gaussian as a distinct target. Match subjects, TR and observation support; tune model order within family on discovery data only; compare common outcomes, not raw likelihood or separately normalized scores.
Planned outputs: baseline_manifest.csv; ablation_metrics.csv; matched_state_results.csv.
Output namespace: validation_results/07_feature_ablation/ (separate from main training).
"""

def main():
    raise NotImplementedError("Validation 07_feature_ablation is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
