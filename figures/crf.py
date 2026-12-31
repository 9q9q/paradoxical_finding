"""Six STC-matched SLCA CRFs with binned points and fitted quadratics.

Units 14, 59, 189, 204, 301, and 330 are the paper sample. Matching uses the
vectorized partner draw from the original figure script. Each fit is
``r = beta c1^2 + r0`` over both signs of contrast.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analysis
import data
from models import infer_amplitudes, load_model
from paths import (
    CHECKPOINT_DIR,
    CRF_C1_LIMIT,
    DATA_DIR,
    FIGURE_DIR,
    PAPER_CRF_UNITS,
    PATCH_SIZE,
    RMS_MIN,
    SEED,
    STC_DIR,
)
from stc import load_demo_package
from stimuli import complete_basis, feature_contrast, match_partners, orthonormal_pair, rms_rows

N_ROWS, N_COLS = 2, 3
GREEN = "green"


def _tensor(values):
    return torch.tensor(np.asarray(values), dtype=torch.float32)


def show_map(ax, image):
    image = np.asarray(image).reshape(PATCH_SIZE, PATCH_SIZE)
    limit = float(np.max(np.abs(image)))
    ax.imshow(image, cmap="gray", vmin=-limit, vmax=limit, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.4)
        spine.set_color("#888888")


def compute(model, arrays, data_dir, config, units):
    _train, test_patches, _meta = data.get_vh_patches(
        data_dir,
        patch_size=PATCH_SIZE,
        stride=int(config["stride"]),
        seed=int(config["seed"]),
        crop=4,
    )
    native = test_patches.numpy().astype(np.float64)
    natural_all = native[rms_rows(native) >= RMS_MIN]
    store = {"unit_ids": np.asarray(units, dtype=np.int64)}
    for unit_id in units:
        unit_id = int(unit_id)
        feat0, feat1 = orthonormal_pair(
            arrays["features"][unit_id, 0], arrays["features"][unit_id, 1]
        )
        basis = complete_basis(np.stack([feat0, feat1]), np.random.default_rng(SEED + unit_id))
        partners = match_partners(natural_all, basis, np.random.default_rng(SEED + 1000 + unit_id))
        c1 = feature_contrast(natural_all, feat0)
        keep = np.abs(c1) <= CRF_C1_LIMIT
        n = int(keep.sum())
        amp = infer_amplitudes(
            model, np.concatenate([natural_all[keep], partners[keep]], axis=0)
        )[:, unit_id]
        store[f"c1_{unit_id}"] = c1[keep].astype(np.float32)
        store[f"nat_{unit_id}"] = amp[:n].astype(np.float32)
        store[f"rand_{unit_id}"] = amp[n:].astype(np.float32)
        print(f"u{unit_id} pairs {n} nat {amp[:n].mean():.3f} rand {amp[n:].mean():.3f}", flush=True)
    return store


def plot(arrays, blob, out_path):
    fig = plt.figure(figsize=(6.6, 5.092))
    outer = fig.add_gridspec(
        N_ROWS, N_COLS, hspace=0.440, wspace=0.36,
        left=0.07, right=0.99, top=0.927, bottom=0.046,
    )
    first = None
    for index, unit_id in enumerate(blob["unit_ids"][: N_ROWS * N_COLS]):
        unit_id = int(unit_id)
        row, col = divmod(index, N_COLS)
        inner = outer[row, col].subgridspec(2, 1, height_ratios=[0.608, 1.0], hspace=0.360)
        header = fig.add_subplot(inner[0])
        header.set_axis_off()
        box = header.get_position()
        side = box.height * fig.get_figheight() / (box.width * fig.get_figwidth())
        gap = 0.03
        for k, left in enumerate((0.5 - gap / 2 - side, 0.5 + gap / 2)):
            show_map(header.inset_axes([left, 0.0, side, 1.0]), arrays["features"][unit_id, k])

        ax = fig.add_subplot(inner[1])
        ax.set_title(f"unit {unit_id}", fontsize=12, pad=3)
        c1 = _tensor(blob[f"c1_{unit_id}"])
        for key, color, marker, label in (
            ("rand", GREEN, "o", "matched noise"),
            ("nat", "black", "s", "natural"),
        ):
            response = _tensor(blob[f"{key}_{unit_id}"])
            centers, mean, sem = (np.asarray(v) for v in analysis.binned_crf(c1, response, n_bins=10))
            sem = np.nan_to_num(sem.astype(np.float64), nan=0.0)
            ok = np.isfinite(mean)
            ax.errorbar(centers[ok], mean[ok], yerr=sem[ok], fmt=marker, color=color,
                        markersize=4.5, lw=1.5, capsize=1.5)
            _beta, _params, x_fit, y_fit = analysis.fit_quadratic_gain(c1, response, positive_only=False)
            ax.plot(x_fit, y_fit, color=color, lw=1.8, label=label)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=10.5, length=2.5)
        ax.set_xticks([-0.5, 0.0, 0.5])
        if index == 0:
            ax.set_xlabel(r"feature contrast $c_1$", fontsize=12)
            ax.set_ylabel("amplitude", fontsize=12)
            first = ax

    handles, labels = first.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=13.5, bbox_to_anchor=(0.53, 1.037))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--stc-dir", type=Path, default=STC_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=FIGURE_DIR / "crf_rand6_fitted.png")
    parser.add_argument("--cache", type=Path, default=FIGURE_DIR / "crf_units.npz")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    arrays, _units, _meta = load_demo_package(args.stc_dir)
    cache = Path(args.cache)
    if cache.exists():
        blob = dict(np.load(cache))
    else:
        model, config = load_model(args.checkpoint_dir, device=args.device)
        blob = compute(model, arrays, args.data_dir, config, PAPER_CRF_UNITS)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **blob)
    plot(arrays, blob, args.out)


if __name__ == "__main__":
    main()
