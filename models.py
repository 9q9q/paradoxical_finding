"""Subspace sparse coding with Jacobian-free dictionary updates and subspace
LCA inference.

Each unit is a 2D subspace. Inference is group soft-threshold LCA on those
maps. Training takes ``inf_iter`` detached LCA steps, then ``grad_steps`` live
steps, and updates the dictionary by SGD through those live steps. Sum/diff
normalization keeps each pair orthonormal.
"""

import json
from pathlib import Path

import numpy as np
import torch

from paths import CHECKPOINT_DIR, PATCH_SIZE, SEED

SUBSPACE_DIM = 2


def as_subspace_dictionary(dictionary):
    """Return a real ``(n_features, n_basis, 2)`` dictionary."""
    dictionary = torch.as_tensor(dictionary)
    if dictionary.ndim == 3 and dictionary.shape[-1] == SUBSPACE_DIM:
        return dictionary.contiguous()
    raise ValueError(
        "dictionary must be real "
        f"(n_features, n_basis, 2), got shape {tuple(dictionary.shape)}"
    )


def concatenated_basis(dictionary):
    """Stack the two maps of every unit as ``(n_features, 2 * n_basis)``."""
    dictionary = as_subspace_dictionary(dictionary)
    return torch.cat([dictionary[:, :, 0], dictionary[:, :, 1]], dim=1)


def sum_diff_orthonormalize(dictionary, max_norm=1.0, eps=1e-8):
    """Symmetric sum/diff of the two maps of each subspace.

    Unit directions ``u`` and ``v`` become ``(u+v)`` and ``(u-v)``, each
    re-unitized, then scaled to ``min(max_norm, ½(‖u‖+‖v‖))``. A pair that
    is already orthogonal with equal map norms is left in place, so a second
    call does not rotate it.
    """
    dictionary = as_subspace_dictionary(dictionary)
    first = dictionary[:, :, 0]
    second = dictionary[:, :, 1]
    first_n = first.norm(p=2, dim=0, keepdim=True).clamp_min(eps)
    second_n = second.norm(p=2, dim=0, keepdim=True).clamp_min(eps)
    pair_dot = (first * second).sum(dim=0, keepdim=True)
    already = (
        (first_n - second_n).abs() < 1e-4
    ) & (pair_dot.abs() < 1e-4) & (first_n > 1e-6)
    if bool(already.all().item()):
        return dictionary
    first_u = first / first_n
    second_u = second / second_n
    sum_map = first_u + second_u
    diff_map = first_u - second_u
    sum_map = sum_map / sum_map.norm(p=2, dim=0, keepdim=True).clamp_min(eps)
    diff_map = diff_map / diff_map.norm(p=2, dim=0, keepdim=True).clamp_min(eps)
    scale = 0.5 * (first_n + second_n)
    scale = torch.minimum(scale, torch.full_like(scale, float(max_norm)))
    out = torch.stack([scale * sum_map, scale * diff_map], dim=-1).to(dictionary.dtype)
    if bool(already.any().item()):
        out = torch.where(already.unsqueeze(-1), dictionary, out)
    return out


class SubspaceSC(object):
    """2D subspace dictionary with SLCA inference and sum/diff normalization.

    Reconstruction is the sum of each unit's two maps times its 2-vector code.
    Codes are the group-thresholded membrane.
    """

    def __init__(
        self,
        n_features,
        n_basis,
        inf_iter=150,
        a_lr=0.1,
        penalty=0.4,
        dict_lr=0.4,
        grad_steps=2,
        slca_eps=1e-8,
        dict_normalize="sum_diff",
        device="cpu",
        seed=0,
    ):
        if dict_normalize != "sum_diff":
            raise ValueError("this release uses sum_diff dictionary normalization")
        self.n_features = n_features
        self.n_basis = n_basis
        self.inf_iter = inf_iter
        self.a_lr = a_lr
        self.penalty = penalty
        self.dict_lr = dict_lr
        self.sparse_fn = "l1"
        self.a_update = "slca"
        self.grad_steps = int(grad_steps)
        self.slca_eps = float(slca_eps)
        self.dict_normalize = dict_normalize
        self.device = torch.device(device)
        self.seed = seed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # Initialize on CPU so a seed does not depend on the CUDA RNG.
        first = torch.randn(n_features, n_basis)
        second = torch.randn(n_features, n_basis)
        dictionary = torch.stack([first, second], dim=-1) / np.sqrt(2.0 * n_features)
        self.dictionary = dictionary.to(self.device)
        self.normalize_dictionary()

    def normalize_dictionary(self):
        self.dictionary = sum_diff_orthonormalize(self.dictionary)

    def set_dictionary(self, dictionary):
        dictionary = as_subspace_dictionary(dictionary).to(self.device)
        self.dictionary = dictionary
        self.n_features = dictionary.shape[0]
        self.n_basis = dictionary.shape[1]
        self.normalize_dictionary()

    def reconstruct(self, codes):
        first = codes[:, :, 0] @ self.dictionary[:, :, 0].t()
        second = codes[:, :, 1] @ self.dictionary[:, :, 1].t()
        return first + second

    def infer(self, data, return_losses=False):
        """Infer SLCA codes. Returns the 2-vector codes, amplitude, and in-plane angle."""
        return self._infer_slca(data, return_losses=return_losses)

    def _slca_drive(self, data):
        """Feedforward current and lateral Gram for the concatenated membrane."""
        basis = concatenated_basis(self.dictionary)
        drive = data @ basis
        eye = torch.eye(2 * self.n_basis, device=basis.device, dtype=basis.dtype)
        gram = basis.t() @ basis - eye
        return drive, gram

    def _slca_threshold(self, membrane):
        """Group soft-threshold. ``penalty`` is the threshold λ."""
        n_basis = self.n_basis
        first = membrane[:, :n_basis]
        second = membrane[:, n_basis:]
        norms = torch.sqrt(first * first + second * second)
        scale = (1.0 - self.penalty / (norms + self.slca_eps)).clamp(min=0.0)
        return torch.cat([scale * first, scale * second], dim=1)

    def _slca_u_step(self, membrane, drive, gram):
        """One LCA step: du = b - u - G a, with a the group threshold of u."""
        active = self._slca_threshold(membrane)
        updated = membrane + self.a_lr * (drive - membrane - active @ gram)
        updated = torch.where(torch.isnan(updated), torch.zeros_like(updated), updated)
        return updated.clamp(-1e4, 1e4)

    def _codes_from_membrane(self, membrane):
        """Thresholded 2-vector code, amplitude √(a1²+a2²+ε²), and a stable angle."""
        n_basis = self.n_basis
        active = self._slca_threshold(membrane)
        first = active[:, :n_basis]
        second = active[:, n_basis:]
        codes = torch.stack([first, second], dim=-1)
        amplitude = torch.sqrt(first * first + second * second + self.slca_eps ** 2)
        magnitude2 = first * first + second * second
        bad = (magnitude2 < self.slca_eps ** 2) | ~(
            torch.isfinite(first) & torch.isfinite(second)
        )
        safe_first = torch.where(bad, torch.ones_like(first), first)
        safe_second = torch.where(bad, torch.zeros_like(second), second)
        angle = torch.where(
            bad, torch.zeros_like(first), torch.atan2(safe_second, safe_first)
        )
        return codes, amplitude, angle

    def _slca_objective(self, data, codes, amplitude):
        """Mean pixel sum of squares plus λ times the mean sum of amplitudes."""
        recon = self.reconstruct(codes)
        mse = (data - recon).pow(2).sum(dim=1).mean()
        return mse + self.penalty * amplitude.sum(dim=1).mean()

    def _infer_slca(self, data, return_losses=False):
        """SLCA. ``inf_iter`` steps are detached; the last ``grad_steps`` are not."""
        data = data.to(self.device)
        drive, gram = self._slca_drive(data)
        membrane = torch.zeros(
            data.shape[0], 2 * self.n_basis, device=self.device, dtype=drive.dtype
        )
        losses = []

        def _monitor():
            codes_step, amplitude_step, _angle_step = self._codes_from_membrane(membrane)
            return float(
                self._slca_objective(data, codes_step, amplitude_step).detach().item()
            )

        with torch.no_grad():
            for _step in range(self.inf_iter):
                membrane = self._slca_u_step(membrane, drive, gram)
                if return_losses:
                    losses.append(_monitor())
        membrane = membrane.detach()
        for _step in range(self.grad_steps):
            membrane = self._slca_u_step(membrane, drive, gram)
            if return_losses:
                with torch.no_grad():
                    losses.append(_monitor())
        codes, amplitude, angle = self._codes_from_membrane(membrane)
        if return_losses:
            return codes, amplitude, angle, losses
        return codes, amplitude, angle

    def _train_batch_jfb(self, batch):
        """SGD on the loss through the live SLCA steps, then sum/diff."""
        data = batch.to(self.device)
        self.dictionary = self.dictionary.detach().requires_grad_(True)
        codes, amplitude, _angle = self._infer_slca(data, return_losses=False)
        loss = self._slca_objective(data, codes, amplitude)
        loss.backward()
        if self.dictionary.grad is None or not torch.isfinite(self.dictionary.grad).all():
            raise RuntimeError("Jacobian-free dictionary gradient is missing or non-finite")
        with torch.no_grad():
            self.dictionary = self.dictionary - self.dict_lr * self.dictionary.grad
            self.normalize_dictionary()
            self.dictionary = self.dictionary.detach()
        if torch.isnan(self.dictionary).any():
            raise ValueError("nan in dictionary after the update")
        return float(loss.detach().item())

    def train_batch(self, batch):
        """One dictionary step on a batch: infer, then update, and return the loss."""
        return self._train_batch_jfb(batch)


def inference_steps(model):
    """Website and paper traces run ``inf_iter + grad_steps`` LCA updates."""
    return int(model.inf_iter) + int(model.grad_steps)


def load_config(path=None):
    """Read a training ``config.json``. Defaults to the paper checkpoint."""
    path = Path(path) if path is not None else CHECKPOINT_DIR / "config.json"
    return json.loads(path.read_text())


def load_model(checkpoint_dir=CHECKPOINT_DIR, device=None, seed=SEED):
    """Load the SLCA model from ``Phi.pt`` and ``config.json``."""
    checkpoint_dir = Path(checkpoint_dir)
    config = load_config(checkpoint_dir / "config.json")
    dictionary = as_subspace_dictionary(
        torch.load(checkpoint_dir / "Phi.pt", map_location="cpu", weights_only=False)
    )
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = SubspaceSC(
        n_features=PATCH_SIZE * PATCH_SIZE,
        n_basis=int(dictionary.shape[1]),
        inf_iter=int(config["inf_iter"]),
        a_lr=float(config["a_lr"]),
        penalty=float(config["penalty"]),
        dict_lr=float(config["dict_lr"]),
        grad_steps=int(config.get("grad_steps", 2)),
        slca_eps=float(config.get("slca_eps", 1e-8)),
        dict_normalize=config.get("dict_normalize", "sum_diff"),
        device=device,
        seed=seed,
    )
    model.set_dictionary(dictionary)
    return model, config


def infer_amplitudes(model, images, batch=1024):
    """Inferred amplitude for every unit on every patch."""
    images = torch.as_tensor(images, dtype=torch.float32, device=model.device)
    parts = []
    with torch.no_grad():
        for start in range(0, images.shape[0], batch):
            _codes, amplitude, _angle = model.infer(images[start : start + batch])
            parts.append(amplitude.detach().cpu())
    return torch.cat(parts, dim=0).numpy().astype(np.float64)
