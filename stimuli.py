"""STC-matched noise partners for website CRFs and paper figures.

A partner keeps the two STC feature contrasts and the native RMS of the
natural patch. Remaining coefficients are a random orthonormal direction.
Website export draws those coefficients one patch at a time. The paper CRF
and gain figures draw them as one batch, which consumes the generator
differently and is kept for figure reproducibility.
"""

import numpy as np

from paths import PATCH_SIZE


def orthonormal_pair(first, second):
    """Unit first feature and a unit second feature orthogonal to it."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first = first / np.linalg.norm(first)
    second = second - first * np.dot(first, second)
    norm = np.linalg.norm(second)
    if norm < 1e-8:
        raise RuntimeError("STC features are nearly parallel")
    return first, second / norm


def complete_basis(locked, rng):
    """Orthonormal basis whose first rows are the locked features."""
    locked = np.asarray(locked, dtype=np.float64)
    n_locked, dim = locked.shape
    noise = rng.normal(size=(dim, dim - n_locked))
    stacked = np.concatenate([locked.T, noise], axis=1)
    basis, _ = np.linalg.qr(stacked)
    for index in range(n_locked):
        if np.dot(basis[:, index], locked[index]) < 0:
            basis[:, index] *= -1
    return basis.T


def match_partner(natural, basis, n_locked, rng):
    """Random partner with the same locked feature contrasts and RMS."""
    natural = np.asarray(natural, dtype=np.float64)
    coeffs = (natural @ basis.T) / PATCH_SIZE
    locked = coeffs[:n_locked]
    residual = float(np.mean(natural ** 2) - np.sum(locked ** 2))
    residual = max(residual, 0.0)
    tail = rng.normal(size=basis.shape[0] - n_locked)
    tail_norm = np.linalg.norm(tail)
    if tail_norm < 1e-12:
        tail = np.ones_like(tail)
        tail_norm = np.linalg.norm(tail)
    coeffs[n_locked:] = tail / tail_norm * np.sqrt(residual)
    partner = PATCH_SIZE * (coeffs @ basis)
    return partner, locked, coeffs


def match_partners(natural, basis, rng, n_locked=2):
    """Vectorized partners used by the paper CRF and gain figures."""
    natural = np.asarray(natural, dtype=np.float64)
    coeffs = (natural @ basis.T) / PATCH_SIZE
    residual = np.maximum(
        np.mean(natural ** 2, axis=1) - np.sum(coeffs[:, :n_locked] ** 2, axis=1),
        0.0,
    )
    tail = rng.normal(size=(natural.shape[0], basis.shape[0] - n_locked))
    tail = tail / np.linalg.norm(tail, axis=1, keepdims=True) * np.sqrt(residual)[:, None]
    coeffs[:, n_locked:] = tail
    return PATCH_SIZE * (coeffs @ basis)


def feature_contrast(images, feature):
    """Projection of each image onto a unit feature, divided by patch size."""
    return (np.asarray(images) @ np.asarray(feature)) / PATCH_SIZE


def rms_rows(images):
    """RMS of each row, or of a single flattened image."""
    images = np.asarray(images, dtype=np.float64)
    if images.ndim == 1:
        return float(np.sqrt(np.mean(images ** 2)))
    return np.sqrt(np.mean(images ** 2, axis=1))


def scale_to_rms(images, target):
    """Scale each patch to ``target`` RMS and drop near-zero frames."""
    images = np.asarray(images, dtype=np.float64)
    rms = rms_rows(images)
    keep = rms > 1e-6
    scaled = images[keep] * (target / rms[keep])[:, None]
    return scaled, keep
