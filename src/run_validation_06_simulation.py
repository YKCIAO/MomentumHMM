"""Validation 06_simulation: Can the candidate recover known dynamics without inventing evidence for discrete regimes?

Status: PLANNED — no experiment implemented.
Dependencies: 00, 01.
Design: Before parameter lock, simulate Gaussian mean/variance switching, switching local trends/autoregressive regimes, combined dynamics, and stationary continuous negative controls (no discrete ground truth). Vary noise, duration, sampling and state separability; use independent simulation development and held-out seeds/conditions; align truth to observed support after preprocessing (handle blurred transition boundaries explicitly). Compare Gaussian deviation-only, Gaussian deviation+momentum, categorical deviation-only, MomentumHMM. Primary ARI with prespecified non-inferiority margin and paired uncertainty, AMI/FO/dwell/transition recovery secondary; no ARI against fabricated labels for stationary controls. Report failures and limits; reserve independent simulation confirmation after lock.
Planned outputs: simulation_manifest.csv; recovery_metrics.csv; null_process_metrics.csv; validity_gate.csv.
Output namespace: validation_results/06_simulation/ (separate from main training).
"""


def main():
    raise NotImplementedError("Validation 06_simulation is a planned entry point; no results have been generated.")


if __name__ == "__main__":
    main()
