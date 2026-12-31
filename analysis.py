"""Contrast-response binning and quadratic gain fits.

Gain is the coefficient ``beta`` in ``r = beta c1^2 + r0``. Paper CRFs fit
both signs of contrast.
"""

import numpy as np
import torch

from utils import vertical_mean


def binned_crf(contrast, response, n_bins=10):
    """Bin feature contrast and return centers, mean response, and SEM."""
    contrast = contrast.detach().cpu().float()
    response = response.detach().cpu().float()
    return vertical_mean(n_bins, contrast, response)


def fit_quadratic_gain(contrast, response, positive_only=False):
    """Fit ``r = beta x^2 + r0`` by ordinary least squares, with ``r0`` free.

    Returns ``(beta, (beta, r0), x_fit, y_fit)``. The last three values are
    ``None`` when fewer than five samples remain.
    """
    contrast = contrast.detach().cpu().float()
    response = response.detach().cpu().float()
    if positive_only:
        mask = contrast > 0
        contrast = contrast[mask]
        response = response[mask]
    if contrast.numel() < 5:
        return np.nan, None, None, None

    x_np = contrast.numpy().astype(np.float64)
    y_np = response.numpy().astype(np.float64)
    design = np.column_stack([x_np ** 2, np.ones_like(x_np)])
    beta_hat, r0_hat = np.linalg.lstsq(design, y_np, rcond=None)[0]
    beta_hat = float(beta_hat)
    r0_hat = float(r0_hat)
    x_fit = np.linspace(float(contrast.min()), float(contrast.max()), 100)
    y_fit = beta_hat * x_fit ** 2 + r0_hat
    return beta_hat, (beta_hat, r0_hat), x_fit, y_fit
