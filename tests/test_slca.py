"""Dictionary orthonormality and a short SLCA reconstruction check."""

import torch

from models import SubspaceSC, sum_diff_orthonormalize


def test_sum_diff_dictionary_is_orthonormal():
    torch.manual_seed(0)
    dictionary = torch.randn(16, 4, 2)
    normalized = sum_diff_orthonormalize(dictionary)
    first = normalized[:, :, 0]
    second = normalized[:, :, 1]
    assert torch.allclose(first.norm(dim=0), torch.ones(4), atol=1e-5)
    assert torch.allclose(second.norm(dim=0), torch.ones(4), atol=1e-5)
    dots = (first * second).sum(dim=0)
    assert torch.allclose(dots, torch.zeros(4), atol=1e-5)


def test_inference_reduces_reconstruction_error():
    torch.manual_seed(1)
    model = SubspaceSC(
        n_features=16,
        n_basis=4,
        inf_iter=12,
        grad_steps=2,
        a_lr=0.1,
        penalty=0.2,
        dict_lr=0.1,
        device="cpu",
        seed=1,
    )
    images = torch.randn(8, 16)
    zero = torch.zeros(8, 4, 2)
    initial = (images - model.reconstruct(zero)).pow(2).mean()
    codes, _amp, _angle = model.infer(images)
    final = (images - model.reconstruct(codes)).pow(2).mean()
    assert float(final) < float(initial)
