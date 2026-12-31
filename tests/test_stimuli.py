"""Matched partners keep feature contrasts and RMS."""

import numpy as np

from stimuli import complete_basis, feature_contrast, match_partner, orthonormal_pair, rms_rows


def test_matched_partner_preserves_contrasts_and_rms():
    rng = np.random.default_rng(0)
    dim = 400
    first = rng.normal(size=dim)
    second = rng.normal(size=dim)
    feat0, feat1 = orthonormal_pair(first, second)
    basis = complete_basis(np.stack([feat0, feat1]), np.random.default_rng(1))
    natural = rng.normal(size=dim)
    partner, locked, _coeffs = match_partner(natural, basis, 2, np.random.default_rng(2))
    assert np.isclose(feature_contrast(partner, feat0), locked[0], atol=1e-10)
    assert np.isclose(feature_contrast(partner, feat1), locked[1], atol=1e-10)
    assert np.isclose(feature_contrast(natural, feat0), locked[0], atol=1e-10)
    assert np.isclose(feature_contrast(natural, feat1), locked[1], atol=1e-10)
    assert np.isclose(rms_rows(partner), rms_rows(natural), atol=1e-10)
