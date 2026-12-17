"""Validation 13_temporal_assumptions: Does feature overlap leave material temporal dependence not captured by the HMM?

Status: PLANNED — no experiment implemented.
Dependencies: 00, 08.
Design: Use held-out predictive checks for symbol bigrams, lag dependence and dwell distributions; compare simulated HMM observations with observed sequences. Compare nonoverlapping feature construction and optional autoregressive categorical/continuous models with matched observation support where feasible; distinguish model adequacy from biological mechanism.
Planned outputs: predictive_checks.csv; overlap_sensitivity.csv; alternative_model_metrics.csv.
Output namespace: validation_results/13_temporal_assumptions/ (separate from main training).
"""

def main():
    raise NotImplementedError("Validation 13_temporal_assumptions is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
