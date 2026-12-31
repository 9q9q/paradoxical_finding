"""Quadratic gains of every eligible SLCA unit, natural against matched noise.

Eligible units have exactly two high STC features. Matching uses the same
vectorized partner draw as the CRF figure.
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
    PATCH_SIZE,
    RMS_MIN,
    SEED,
    STC_DIR,
)
from stc import load_demo_package
from stimuli import complete_basis, feature_contrast, match_partners, orthonormal_pair, rms_rows


def _tensor(values):
    return torch.tensor(np.asarray(values), dtype=torch.float32)


def gain(contrast, response):
    beta, *_ = analysis.fit_quadratic_gain(_tensor(contrast), _tensor(response), positive_only=False)
    return float(beta)


def compute(model, arrays, data_dir, config):
    _train, test_patches, _meta = data.get_vh_patches(
        data_dir,
        patch_size=PATCH_SIZE,
        stride=int(config["stride"]),
        seed=int(config["seed"]),
        crop=4,
    )
    native = test_patches.numpy().astype(np.float64)
    natural_all = native[rms_rows(native) >= RMS_MIN]
    units = np.flatnonzero(arrays["n_high"] >= 2)
    gains_nat, gains_rand, n_pairs = [], [], []
    amp_natural = infer_amplitudes(model, natural_all)
    for unit_id in units:
        unit_id = int(unit_id)
        feat0, feat1 = orthonormal_pair(
            arrays["features"][unit_id, 0], arrays["features"][unit_id, 1]
        )
        basis = complete_basis(np.stack([feat0, feat1]), np.random.default_rng(SEED + unit_id))
        partners = match_partners(natural_all, basis, np.random.default_rng(SEED + 1000 + unit_id))
        c1 = feature_contrast(natural_all, feat0)
        keep = np.abs(c1) <= CRF_C1_LIMIT
        amp_rand = infer_amplitudes(model, partners[keep])[:, unit_id]
        gains_nat.append(gain(c1[keep], amp_natural[keep, unit_id]))
        gains_rand.append(gain(c1[keep], amp_rand))
        n_pairs.append(int(keep.sum()))
        print(f"u{unit_id} nat {gains_nat[-1]:.3f} rand {gains_rand[-1]:.3f}", flush=True)
    return {
        "unit_ids": units,
        "gains_nat": np.asarray(gains_nat),
        "gains_rand": np.asarray(gains_rand),
        "n_pairs": np.asarray(n_pairs),
    }


def plot(arrays, merged, out_path):
    n_high = arrays["n_high"][merged["unit_ids"]]
    exactly_two = n_high == 2
    nat, rand = merged["gains_nat"][exactly_two], merged["gains_rand"][exactly_two]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    hi = 1.05 * float(max(nat.max(), rand.max()))
    lo = min(0.0, float(min(nat.min(), rand.min())))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
    ax.scatter(rand, nat, s=22, facecolors="none", edgecolors="k", linewidths=1.0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("gain (matched noise)", fontsize=12)
    ax.set_ylabel("gain (natural)", fontsize=12)
    ax.tick_params(labelsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("wrote", out_path)
    print(
        f"n={len(nat)} natural higher={int((nat > rand).sum())} "
        f"matched higher={int((rand > nat).sum())}"
    )
    print(
        f"median nat {np.median(nat):.2f} median rand {np.median(rand):.2f} "
        f"median ratio {np.median(nat / rand):.3f}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--stc-dir", type=Path, default=STC_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=FIGURE_DIR / "gains_all.png")
    parser.add_argument("--cache", type=Path, default=FIGURE_DIR / "gains_all.npz")
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    arrays, _units, _meta = load_demo_package(args.stc_dir)
    cache = Path(args.cache)
    if cache.exists():
        merged = dict(np.load(cache))
    else:
        model, config = load_model(args.checkpoint_dir, device=args.device)
        merged = compute(model, arrays, args.data_dir, config)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **merged)
    plot(arrays, merged, args.out)


if __name__ == "__main__":
    main()
