"""Validation 03_seed_stability: Are inferred states robust to EM initialization?

Status: PLANNED — no experiment implemented.
Dependencies: 00, 02.
Design: Repeated independent starts for candidate specifications; retain failed fits, align equal-K states using prespecified emission-based costs, assess spatial occupancy and temporal metrics separately on common held-out subjects; report median, worst-state and uncertainty, not just best seed.
Planned outputs: seed_runs.csv; state_matches.csv; stability_summary.csv.
Output namespace: validation_results/03_seed_stability/ (separate from main training).
"""

def main():
    raise NotImplementedError("Validation 03_seed_stability is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
