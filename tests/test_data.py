"""Crop, patch count, and train/test split on a tiny synthetic stack."""

import torch

from data import patchify, patches_from_images, split_patches


def test_patch_count_matches_stride():
    images = torch.zeros(3, 1, 10, 10)
    patches = patchify(images, patch_size=4, stride=2)
    n_along = (10 - 4) // 2 + 1
    assert patches.shape == (3 * n_along * n_along, 1, 4, 4)


def test_train_test_split_is_deterministic():
    images = torch.randn(4, 1, 12, 12)
    flat, meta = patches_from_images(images, patch_size=4, stride=4, crop=2)
    train_a, test_a, n_total, n_sel = split_patches(flat, seed=0, train_frac=0.75)
    train_b, test_b, _, _ = split_patches(flat, seed=0, train_frac=0.75)
    assert meta["n_patches"] == n_total == n_sel
    assert train_a.shape[0] + test_a.shape[0] == n_sel
    assert torch.equal(train_a, train_b)
    assert torch.equal(test_a, test_b)
    assert train_a.shape[1] == 16
