"""Whitening, planted STC directions, and the neighbor-pass rule."""

import numpy as np
import torch

from stc import neighbor_pass, response_correlation, sorted_eigh, stimulus_whitener


def test_whitening_keeps_requested_axes():
    rng = np.random.default_rng(0)
    patches = rng.normal(size=(80, 12))
    white = stimulus_whitener(patches, keep_frac=0.5)
    assert white["n_keep"] == 6
    whitened_cov = (white["whitened"].T @ white["whitened"]) / (white["whitened"].shape[0] - 1)
    leading = np.diag(whitened_cov)[: white["n_keep"]]
    assert np.allclose(leading, 1.0, atol=0.15)


def test_planted_high_variance_direction_is_recovered():
    rng = np.random.default_rng(1)
    n, dim = 800, 8
    direction = np.zeros(dim)
    direction[0] = 1.0
    patches = rng.normal(size=(n, dim))
    patches[:, 0] *= 3.0
    amplitude = np.exp(patches[:, 0])
    white = stimulus_whitener(patches, keep_frac=1.0)
    whitened = torch.tensor(white["whitened"], dtype=torch.float32)
    corr = response_correlation(whitened, torch.tensor(amplitude, dtype=torch.float32))
    _evals, evecs = sorted_eigh(corr)
    recovered = white["evecs"] @ (white["inv_scale"] * evecs[:, 0].numpy())
    recovered = recovered / np.linalg.norm(recovered)
    assert abs(float(np.dot(recovered, direction))) > 0.8


def test_neighbor_pass_marks_leading_gap():
    evals = np.concatenate(
        [np.array([8.0, 7.4, 2.0]), np.linspace(1.9, 0.4, 16)]
    )
    failed_first = np.array([False, False] + [True] * (evals.size - 2))
    passed, diffs, _lo, hi = neighbor_pass(evals, failed_first, n_sd=10)
    assert diffs[1] == evals[1] - evals[2]
    assert bool(passed[0]) and bool(passed[1])
    assert not bool(passed[2])
    assert np.isfinite(hi)
