"""Absolute-residual split conformal intervals, audited under spatial shift."""

import numpy as np


def conformal_radius(y, pred, alpha=.1):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    if y.ndim != 1 or y.shape != pred.shape or not len(y):
        raise ValueError("Nonempty matching one-dimensional arrays are required")
    if not 0 < alpha < 1 or not np.all(np.isfinite(y + pred)):
        raise ValueError("Invalid alpha or calibration observations")
    rank = int(np.ceil((len(y) + 1) * (1 - alpha)))
    # Infinite radius is the valid small-sample answer when the rank is n+1.
    return float(np.partition(abs(y - pred), rank - 1)[rank - 1]) if rank <= len(y) else float("inf")


def intervals(pred, radius):
    pred = np.asarray(pred, float)
    if np.isnan(radius) or radius < 0 or np.any(~np.isfinite(pred)) or np.any(pred < 0):
        raise ValueError("Nonnegative finite predictions and radius are required")
    return np.maximum(0, pred - radius), pred + radius


def interval_metrics(y, lower, upper):
    y, lower, upper = (np.asarray(a, float) for a in (y, lower, upper))
    if not (y.shape == lower.shape == upper.shape) or np.any(lower > upper):
        raise ValueError("Invalid interval arrays")
    return {"coverage": float(np.mean((y >= lower) & (y <= upper))), "mean_width_mg_ha": float(np.mean(upper - lower))}
