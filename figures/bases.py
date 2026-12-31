"""Random subset of SLCA subspace basis functions.

Twelve units are drawn from the paper dictionary and shown as an 8-column by
3-row grid of maps. Each pair sits side by side. Horizontal gaps between
subspaces are slightly larger than the gap between the two bases of a pair.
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

from models import as_subspace_dictionary
from paths import CHECKPOINT_DIR, FIGURE_DIR, N_BASIS, PATCH_SIZE, SEED

N_PAIRS = 12
N_MAP_COLS = 8
N_ROWS = 3
PAIRS_PER_ROW = N_MAP_COLS // 2
MAP = 0.92
WITHIN_GAP = 0.040
BETWEEN_GAP = 0.110
ROW_GAP = 0.110
LEFT = 0.06
RIGHT = 0.06
TOP = 0.06
BOTTOM = 0.06


def show_map(ax, image):
    image = np.asarray(image).reshape(PATCH_SIZE, PATCH_SIZE)
    limit = float(np.max(np.abs(image)))
    ax.imshow(image, cmap="gray", vmin=-limit, vmax=limit, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def sample_units(n_basis, n_pairs, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_basis, size=n_pairs, replace=False))


def plot(dictionary, unit_ids, out_path):
    pair_width = 2 * MAP + WITHIN_GAP
    width = LEFT + PAIRS_PER_ROW * pair_width + (PAIRS_PER_ROW - 1) * BETWEEN_GAP + RIGHT
    height = TOP + N_ROWS * MAP + (N_ROWS - 1) * ROW_GAP + BOTTOM
    fig = plt.figure(figsize=(width, height), facecolor="white")

    def rect(x, y, w, h):
        return [x / width, y / height, w / width, h / height]

    for index, unit_id in enumerate(unit_ids):
        row, pair_col = divmod(index, PAIRS_PER_ROW)
        x0 = LEFT + pair_col * (pair_width + BETWEEN_GAP)
        y = BOTTOM + (N_ROWS - 1 - row) * (MAP + ROW_GAP)
        for basis, x in ((0, x0), (1, x0 + MAP + WITHIN_GAP)):
            ax = fig.add_axes(rect(x, y, MAP, MAP))
            show_map(ax, dictionary[:, int(unit_id), basis])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    fig.savefig(out_path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print("wrote", out_path)
    print("units", " ".join(str(int(u)) for u in unit_ids))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--out", type=Path, default=FIGURE_DIR / "basis_pairs.png")
    parser.add_argument("--n-pairs", type=int, default=N_PAIRS)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.n_pairs != N_PAIRS:
        raise ValueError(f"this figure is laid out for {N_PAIRS} pairs")
    dictionary = as_subspace_dictionary(
        torch.load(Path(args.checkpoint_dir) / "Phi.pt", map_location="cpu", weights_only=False)
    ).numpy()
    n_basis = int(dictionary.shape[1])
    if n_basis != N_BASIS:
        print(f"dictionary has {n_basis} subspaces", flush=True)
    unit_ids = sample_units(n_basis, args.n_pairs, args.seed)
    plot(dictionary, unit_ids, args.out)


if __name__ == "__main__":
    main()
