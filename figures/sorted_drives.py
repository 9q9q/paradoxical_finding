"""Sorted feedforward drives of units j != i for natural patches and matched noise.

Same patch selection as the website CRFs, for recorded unit i = 172. Partners
keep the two STC feature contrasts and the native patch energy, with the
residual drawn in the complementary subspace. Drives are divided by patch
L2 norm. Lines are medians and bands are 10th-90th percentiles across patches.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data
from models import as_subspace_dictionary
from paths import (
    CHECKPOINT_DIR,
    CRF_C1_LIMIT,
    DATA_DIR,
    FIGURE_DIR,
    MATCH_UNIT,
    PATCH_SIZE,
    RMS_MIN,
    SEED,
    STC_DIR,
    STRIDE,
)
from stc import load_demo_package
from stimuli import feature_contrast, orthonormal_pair, rms_rows


def match_locked_partners(images, feat0, feat1, seed, device):
    """Partners that keep the two feature projections and residual energy."""
    features = torch.stack([feat0, feat1], dim=1)
    locked = images @ features
    residual = (images.pow(2).sum(1) - locked.pow(2).sum(1)).clamp_min(0)
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(images.shape, generator=generator, device=device)
    noise = noise - (noise @ features) @ features.T
    noise = noise / noise.norm(dim=1, keepdim=True) * residual.sqrt()[:, None]
    return locked @ features.T + noise


def sorted_drives(images, dictionary, unit, scale):
    first_maps = dictionary[:, :, 0]
    second_maps = dictionary[:, :, 1]
    drives = torch.sqrt((images @ first_maps) ** 2 + (images @ second_maps) ** 2)
    others = torch.arange(dictionary.shape[1], device=images.device) != unit
    ranked = (drives[:, others] / scale).sort(dim=1, descending=True).values
    return ranked.detach().cpu().numpy()


def compute(checkpoint_dir, stc_dir, data_dir, device, unit):
    arrays, _units, _meta = load_demo_package(stc_dir)
    dictionary = as_subspace_dictionary(
        torch.load(Path(checkpoint_dir) / "Phi.pt", map_location="cpu", weights_only=False)
    ).to(device)
    _train, test_patches, _meta = data.get_vh_patches(
        data_dir, patch_size=PATCH_SIZE, stride=STRIDE, seed=SEED, crop=4
    )
    images = test_patches.float()
    images = images[torch.from_numpy(rms_rows(images.numpy()) >= RMS_MIN)].to(device)
    feat0, feat1 = orthonormal_pair(
        arrays["features"][unit, 0], arrays["features"][unit, 1]
    )
    feat0 = torch.tensor(feat0, dtype=torch.float32, device=device)
    feat1 = torch.tensor(feat1, dtype=torch.float32, device=device)
    contrast = feature_contrast(images.detach().cpu().numpy(), feat0.detach().cpu().numpy())
    natural = images[np.abs(contrast) <= CRF_C1_LIMIT]
    matched = match_locked_partners(natural, feat0, feat1, SEED, device)
    scale = natural.pow(2).sum(1).sqrt()[:, None]
    natural_sorted = sorted_drives(natural, dictionary, unit, scale)
    matched_sorted = sorted_drives(matched, dictionary, unit, scale)
    print("patches", len(natural_sorted))
    return natural_sorted, matched_sorted


def plot(natural_sorted, matched_sorted, out_path):
    n_units = natural_sorted.shape[1] + 1
    x = np.arange(1, n_units)
    fig, ax = plt.subplots(figsize=(4.8, 3.675))
    for values, color, label in (
        (natural_sorted, "black", "natural"),
        (matched_sorted, "green", "matched noise"),
    ):
        lo, med, hi = np.percentile(values, [10, 50, 90], axis=0)
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(x, med, color=color, lw=1.8, label=label)
    ax.set_title(r"sorted drives for units $j \neq i$", fontsize=13.5)
    ax.set_xlabel(r"units sorted by drive $\|\mathbf{b}_j\|_2$", fontsize=12.375)
    ax.set_ylabel(r"$\|\mathbf{b}_j\|_2 \,/\, \|\mathbf{x}\|_2$", fontsize=12.375)
    ax.set_xlim(1, n_units - 1)
    ax.set_ylim(0)
    ax.tick_params(labelsize=11.25)
    handles = [
        (plt.Line2D([], [], color="black", lw=1.8), Patch(facecolor="black", alpha=0.18, lw=0)),
        (plt.Line2D([], [], color="green", lw=1.8), Patch(facecolor="green", alpha=0.18, lw=0)),
    ]
    ax.legend(
        handles,
        ["natural", "matched noise"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        frameon=False,
        fontsize=11.25,
        title="shaded: 10th\N{EN DASH}90th percentile",
        title_fontsize=11.25,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("wrote", out_path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--stc-dir", type=Path, default=STC_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=FIGURE_DIR / "sorted_drives.png")
    parser.add_argument("--unit", type=int, default=MATCH_UNIT)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    natural_sorted, matched_sorted = compute(
        args.checkpoint_dir, args.stc_dir, args.data_dir, device, args.unit
    )
    plot(natural_sorted, matched_sorted, args.out)


if __name__ == "__main__":
    main()
