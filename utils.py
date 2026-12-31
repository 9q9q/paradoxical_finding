"""Local copies of the contrast, SNR, binning, and patch-grid helpers.

These replace the gutils imports used by the original training and analysis
scripts. Contrast is RMS. ``vertical_mean`` bins a scatter into equal-width
intervals. ``vis_patches`` draws a square grid of flattened patches.
"""

import numpy as np
import torch
from torchvision.utils import make_grid
import matplotlib.pyplot as plt


def global_contrast(imgs):
    """RMS contrast of each flattened patch.

    Parameters
    ----------
    imgs : torch.Tensor
        Shape ``(n_examples, patch_size ** 2)``.
    """
    return torch.sqrt(torch.mean(imgs ** 2, axis=1))


def adjust_contrast(imgs, contrast=0.32):
    """Scale each patch so its RMS equals ``contrast``."""
    return contrast * imgs / global_contrast(imgs).unsqueeze(1)


def calc_snr_batch(vref, vcmp, eps=1e-12):
    """Per-example SNR in dB of ``vcmp`` against reference ``vref``."""
    vref = torch.where(torch.isfinite(vref), vref, torch.zeros_like(vref))
    vcmp = torch.where(torch.isfinite(vcmp), vcmp, torch.zeros_like(vcmp))
    signal = torch.einsum("ij,ij->i", vref, vref)
    noise = torch.einsum("ij,ij->i", vref - vcmp, vref - vcmp).clamp_min(eps)
    ratio = (signal / noise).clamp_min(eps)
    return 10.0 * torch.log10(ratio)


def vertical_mean(nbins, x, y):
    """Mean and SEM of ``y`` in ``nbins`` equal-width bins of ``x``.

    The last sample at ``x.max()`` is included by adding one extra edge.
    Empty bins return NaN.
    """
    nbins += 1
    bins = torch.linspace(x.min(), x.max(), nbins)
    avg = torch.zeros(nbins - 1)
    sem = torch.zeros(nbins - 1)
    for i in range(nbins - 1):
        idx = torch.where((x >= bins[i]) & (x < bins[i + 1]))[0]
        avg[i] = y[idx].mean()
        sem[i] = y[idx].std() / np.sqrt(len(idx))
    bin_centers = (bins[:-1] + bins[1:]) / 2
    return bin_centers, avg, sem


def _auto_grid_ncol(batch_size):
    """Wide exact factorization of ``batch_size`` for a patch grid."""
    if batch_size <= 1:
        return max(batch_size, 1)
    best_ncol = batch_size
    best_aspect = float("inf")
    for nrow in range(1, int(np.sqrt(batch_size)) + 1):
        if batch_size % nrow != 0:
            continue
        ncol = batch_size // nrow
        aspect = ncol / nrow
        if aspect < best_aspect:
            best_aspect = aspect
            best_ncol = ncol
    return best_ncol


def vis_patches(
    patches,
    title="",
    figsize=None,
    ncol=None,
    pad_value="min",
    show=True,
    vmin=None,
    vmax=None,
    fontsize=20,
    pad_size=1,
):
    """Draw flattened square patches on the current matplotlib figure."""
    if patches.dim() == 2:
        channels = 1
        patches = patches.unsqueeze(1)
    else:
        channels = patches.size(1)
    batch_size = patches.size(0)
    size = int(np.sqrt(patches.size(-1)))
    img_grid = [
        torch.reshape(patches[i], (channels, size, size)) for i in range(batch_size)
    ]
    if pad_value != 0:
        if pad_value == "min":
            pad_value = torch.min(patches).item()
        elif pad_value == "max":
            pad_value = torch.max(patches).item()
    if ncol is None:
        ncol = _auto_grid_ncol(batch_size)
    out = make_grid(img_grid, padding=pad_size, nrow=ncol, pad_value=pad_value)
    out = out[0] if channels == 1 else out
    plt.xticks([])
    plt.yticks([])
    plt.title(title, fontsize=fontsize)
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_frame_on(False)
    if figsize:
        fig.set_size_inches(figsize)
    if vmin is not None and vmax is not None:
        plt.imshow(out, cmap="gray", vmin=vmin, vmax=vmax)
    else:
        plt.imshow(out, cmap="gray")
    if show:
        plt.show()
