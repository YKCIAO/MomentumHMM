from __future__ import annotations

import numpy as np


def ensure_3d(data: np.ndarray) -> np.ndarray:
    if not isinstance(data, np.ndarray):
        raise TypeError("Input data must be a numpy array.")
    if data.ndim != 3:
        raise ValueError(
            f"Expected data shape [subjects, rois, time], got {data.shape}."
        )
    if min(data.shape) < 1 or data.shape[-1] < 2:
        raise ValueError("Empty data or fewer than two time points.")
    x = data.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Input contains NaN or Inf.")
    if np.any(np.std(x, axis=-1) <= 1e-12):
        raise ValueError("Constant or near-constant ROI sequence.")
    return x


def validate_threshold(threshold: float) -> None:
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError(f"Threshold must be non-negative, got {threshold}.")


def validate_alpha_beta(alpha: float, beta: float) -> None:
    if alpha <= 0 or beta <= 0:
        raise ValueError(f"alpha and beta must be positive, got {alpha}, {beta}.")