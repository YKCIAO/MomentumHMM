"""Validation 15_transition_sharing: Does shared transition structure materially constrain regional or age-related results? (Optional)

Status: PLANNED — no experiment implemented.
Dependencies: 00, 05, 12.
Design: Hold emission definitions fixed; compare shared, network-specific and ROI-specific transitions under regularization and held-out subject validation. Distinguish empirical decoded transitions from fitted transition parameters; assess effects on occupancy/dwell/age estimates. No changes to main HMM by default.
Planned outputs: transition_model_metrics.csv; state_metric_comparison.csv.
Output namespace: validation_results/15_transition_sharing/ (separate from main training).
"""

def main():
    raise NotImplementedError("Validation 15_transition_sharing is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
