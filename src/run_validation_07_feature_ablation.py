"""Validation 07_feature_ablation: What do momentum and symbolic encoding each add?

Status: PLANNED — no experiment implemented.
Dependencies: 00, 05, 16; 06 if required by protocol.
Design: Matched 2x2: Gaussian deviation-only, Gaussian deviation+momentum, categorical deviation-only, categorical deviation+momentum. Identical subject-ROI sequence support, K and comparable train/selection budget; validate three-symbol categorical control in validation adapter only (core nine-symbol fitter unchanged). Evaluate locked models on common outcomes and held-out simulations if required; no raw likelihood comparison across observation spaces. Direct symbolic statistics and whole-brain Gaussian are secondary, distinct targets.
Planned outputs: baseline_manifest.csv; ablation_metrics.csv; matched_state_results.csv.
Output namespace: validation_results/07_feature_ablation/ (separate from main training).
"""


def main():
    raise NotImplementedError("Validation 07_feature_ablation is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
