"""Touryan et al. 2005/Felsen et al. 2005 spike-triggered covariance for the SLCA dictionary.

The STC ensemble is the training patches scaled to their median RMS.
Whitening keeps every covariance axis. A feature is significant when
its eigenvalue lies outside a 10-SD shuffle band and also passes the
neighbor eigenvalue check.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import data
from models import infer_amplitudes, load_model
from paths import (
    CHECKPOINT_DIR,
    DATA_DIR,
    EXPERIMENT_NAME,
    PATCH_SIZE,
    SEED,
    STC_DIR,
    STC_KEEP_FRAC,
)
from stimuli import rms_rows, scale_to_rms

DIM = PATCH_SIZE * PATCH_SIZE
N_SHUFFLE = 50
N_SD = 10
N_STORE = 8


def stimulus_whitener(patches, keep_frac=STC_KEEP_FRAC):
    """Touryan whitening of the STC ensemble.

    Mean-subtract, rotate onto the stimulus-covariance eigenvectors, and
    divide only the leading coefficients by sqrt(eigenvalue). Trailing
    coefficients stay unnormalized so small eigenvalues do not amplify noise.
    """
    patches = np.asarray(patches, dtype=np.float64)
    mean = patches.mean(axis=0)
    centered = patches - mean
    cov = (centered.T @ centered) / max(centered.shape[0] - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.clip(evals[order], 0.0, None)
    evecs = evecs[:, order]
    n_keep = int(round(keep_frac * patches.shape[1]))
    n_keep = min(max(n_keep, 1), patches.shape[1])
    scale = np.ones(patches.shape[1], dtype=np.float64)
    positive = evals[:n_keep] > 1e-12
    scale[:n_keep][positive] = 1.0 / np.sqrt(evals[:n_keep][positive])
    whitened = (centered @ evecs) * scale
    inv_scale = np.ones(patches.shape[1], dtype=np.float64)
    inv_scale[:n_keep][positive] = np.sqrt(evals[:n_keep][positive])
    return {
        "whitened": whitened,
        "evecs": evecs,
        "evals": evals,
        "n_keep": n_keep,
        "inv_scale": inv_scale,
        "mean": mean,
        "centered": centered,
    }


def response_correlation(whitened, amplitude):
    """Response-weighted stimulus correlation, Touryan's STC matrix."""
    total = amplitude.sum()
    if float(total) <= 0:
        return None
    weight = amplitude / total
    return whitened.T @ (whitened * weight[:, None])


def _symmetric_eigh(matrix, vectors=True):
    """Symmetric eigendecomposition, with a torch.symeig fallback for older builds."""
    if hasattr(torch.linalg, "eigh"):
        if vectors:
            return torch.linalg.eigh(matrix)
        return torch.linalg.eigvalsh(matrix), None
    evals, evecs = torch.symeig(matrix, eigenvectors=vectors)
    return evals, evecs if vectors else None


def sorted_eigh(matrix, vectors=True):
    if vectors:
        evals, evecs = _symmetric_eigh(matrix, vectors=True)
        order = torch.argsort(evals, descending=True)
        return evals[order], evecs[:, order]
    evals, _evecs = _symmetric_eigh(matrix, vectors=False)
    return torch.sort(evals, descending=True).values, None


def neighbor_pass(evals, failed_first, n_sd=N_SD):
    """Touryan neighbor-eigenvalue check on a descending spectrum.

    The control band is the neighbor differences of eigenvalues that failed
    the first test. If fewer than 10 eigenvalues fail that test, the control
    is taken from neighbor differences after the leading cluster. The
    significant block ends at the largest gap among the first six neighbor
    differences, if that gap exceeds the control.
    """
    diffs = evals[:-1] - evals[1:]
    control = diffs[failed_first[:-1]]
    if control.size < 10:
        control = diffs[10:]
    passed = np.zeros(evals.shape[0], dtype=bool)
    if control.size < 3:
        return passed, diffs, np.nan, np.nan
    mean = float(control.mean())
    sd = float(control.std(ddof=1))
    hi = mean + n_sd * sd
    lo = mean - n_sd * sd
    lead = diffs[:6]
    if lead.size and float(lead.max()) > hi:
        passed[: int(np.argmax(lead)) + 1] = True
    return passed, diffs, lo, hi


def stc_unit(whitened, amplitude, inv_scale, evecs, rng):
    """Significant STC features of one unit, mapped back to pixel space."""
    amplitude = torch.as_tensor(amplitude, device=whitened.device, dtype=whitened.dtype)
    corr = response_correlation(whitened, amplitude)
    if corr is None:
        return None
    evals_t, evecs_w = sorted_eigh(corr)
    shuffled = []
    for _index in range(N_SHUFFLE):
        perm = torch.as_tensor(
            rng.permutation(amplitude.shape[0]), device=whitened.device
        )
        corr_s = response_correlation(whitened, amplitude[perm])
        shuffled.append(sorted_eigh(corr_s, vectors=False)[0])
    shuffled = torch.stack(shuffled, dim=0)
    evals = evals_t.detach().cpu().numpy()
    ctrl_mean = shuffled.mean(dim=0).detach().cpu().numpy()
    ctrl_sd = shuffled.std(dim=0, unbiased=True).detach().cpu().numpy()
    hi = ctrl_mean + N_SD * ctrl_sd
    lo = ctrl_mean - N_SD * ctrl_sd
    outside = (evals > hi) | (evals < lo)
    neighbor, diffs, diff_lo, diff_hi = neighbor_pass(evals, ~outside)
    significant = outside & neighbor
    high = np.flatnonzero(significant & (evals > hi))
    features = []
    evecs_w = evecs_w.detach().cpu().numpy()
    for rank in high:
        pixel = evecs @ (inv_scale * evecs_w[:, rank])
        norm = np.linalg.norm(pixel)
        if norm < 1e-12:
            continue
        features.append(pixel / norm)
    return {
        "evals": evals,
        "ctrl_mean": ctrl_mean,
        "ctrl_sd": ctrl_sd,
        "hi": hi,
        "lo": lo,
        "outside": outside,
        "neighbor": neighbor,
        "significant": significant,
        "high": high,
        "features": features,
        "diffs": diffs,
        "diff_lo": diff_lo,
        "diff_hi": diff_hi,
    }


def subspace_overlap(features, atom):
    """Mean squared cosine between the STC plane and the dictionary plane."""
    if len(features) == 0:
        return np.nan
    stc = np.stack(features[:2], axis=1)
    dictionary = np.stack(
        [
            atom[:, 0].detach().cpu().numpy(),
            atom[:, 1].detach().cpu().numpy(),
        ],
        axis=1,
    ).astype(np.float64)
    dictionary /= np.linalg.norm(dictionary, axis=0, keepdims=True).clip(min=1e-12)
    gram = stc.T @ dictionary
    return float(np.sum(gram ** 2) / min(stc.shape[1], 2))


def compute_stc(model, train_patches, seed=SEED, keep_frac=STC_KEEP_FRAC):
    """Infer training amplitudes and compute STC for every unit."""
    native = np.asarray(train_patches, dtype=np.float64)
    stc_rms = float(np.median(rms_rows(native)))
    stc_patches, keep = scale_to_rms(native, stc_rms)
    print(
        f"STC patches {stc_patches.shape} | RMS {stc_rms:.6f} | "
        f"dropped {int((~keep).sum())}",
        flush=True,
    )
    white = stimulus_whitener(stc_patches, keep_frac=keep_frac)
    print(
        f"kept {white['n_keep']} of {DIM} covariance axes | "
        f"leading eigenvalue {white['evals'][0]:.4g}",
        flush=True,
    )
    print("inferring STC amplitudes", flush=True)
    amplitudes = infer_amplitudes(model, stc_patches.astype(np.float32))
    whitened = torch.tensor(
        white["whitened"], device=model.device, dtype=torch.float32
    )
    dictionary = model.dictionary.detach().cpu()
    n_units = int(dictionary.shape[1])
    results = []
    n_high = np.zeros(n_units, dtype=int)
    overlaps = np.full(n_units, np.nan)
    for unit_id in range(n_units):
        result = stc_unit(
            whitened,
            amplitudes[:, unit_id],
            white["inv_scale"],
            white["evecs"],
            np.random.default_rng(seed + unit_id),
        )
        results.append(result)
        if result is None:
            continue
        n_high[unit_id] = len(result["features"])
        overlaps[unit_id] = subspace_overlap(
            result["features"], dictionary[:, unit_id, :]
        )
        if unit_id % 50 == 0 or unit_id == n_units - 1:
            print(
                f"u{unit_id} | high features {n_high[unit_id]} | "
                f"overlap {overlaps[unit_id]:.3f}",
                flush=True,
            )
    print(
        "units with 0 / 1 / 2 / 3+ high features: "
        f"{np.sum(n_high == 0)} / {np.sum(n_high == 1)} / "
        f"{np.sum(n_high == 2)} / {np.sum(n_high >= 3)}"
    )
    return {
        "results": results,
        "n_high": n_high,
        "overlaps": overlaps,
        "white": white,
        "stc_rms": stc_rms,
        "n_stc_patches": int(stc_patches.shape[0]),
        "dictionary": dictionary,
        "keep_frac": float(keep_frac),
    }


def _store_features(result):
    features = np.zeros((N_STORE, DIM), dtype=np.float64)
    high_ranks = np.full(N_STORE, -1, dtype=np.int64)
    if result is None:
        return features, high_ranks, 0
    n_store = min(len(result["features"]), N_STORE)
    for index in range(n_store):
        features[index] = result["features"][index]
        high_ranks[index] = int(result["high"][index])
    return features, high_ranks, n_store


def save_stc_package(package, out_dir, experiment_name):
    """Write the cache and the demo package used by figures and the website."""
    out_dir = Path(out_dir)
    cache_dir = out_dir / "cache"
    demo_dir = out_dir / "demo"
    cache_dir.mkdir(parents=True, exist_ok=True)
    demo_dir.mkdir(parents=True, exist_ok=True)

    results = package["results"]
    dictionary = package["dictionary"]
    n_units = len(results)
    evals = np.zeros((n_units, DIM), dtype=np.float64)
    hi = np.zeros((n_units, DIM), dtype=np.float64)
    lo = np.zeros((n_units, DIM), dtype=np.float64)
    features = np.zeros((n_units, N_STORE, DIM), dtype=np.float64)
    high_ranks = np.full((n_units, N_STORE), -1, dtype=np.int64)
    n_store = np.zeros(n_units, dtype=np.int64)
    for unit_id, result in enumerate(results):
        if result is None:
            continue
        evals[unit_id] = result["evals"]
        hi[unit_id] = result["hi"]
        lo[unit_id] = result["lo"]
        features[unit_id], high_ranks[unit_id], n_store[unit_id] = _store_features(result)

    np.savez_compressed(
        cache_dir / "stc_cache.npz",
        evals=evals,
        hi=hi,
        lo=lo,
        n_high=package["n_high"],
        overlaps=package["overlaps"],
        high_ranks=high_ranks,
        features=features,
        n_store=n_store,
        stc_rms=np.asarray(package["stc_rms"]),
        dictionary=dictionary.numpy(),
    )

    dict_first = dictionary[:, :, 0].numpy().astype(np.float64)
    dict_second = dictionary[:, :, 1].numpy().astype(np.float64)
    units = []
    for unit_id in range(n_units):
        maps = [dict_first[:, unit_id], dict_second[:, unit_id]]
        maps.extend(features[unit_id, index] for index in range(int(n_store[unit_id])))
        map_limit = float(np.max(np.abs(np.stack(maps))))
        ranks = [int(rank) for rank in high_ranks[unit_id] if int(rank) >= 0]
        units.append(
            {
                "unit_id": unit_id,
                "n_high": int(package["n_high"][unit_id]),
                "n_store": int(n_store[unit_id]),
                "overlap": float(package["overlaps"][unit_id]),
                "high_ranks": ranks,
                "map_limit": map_limit,
            }
        )

    white = package["white"]
    np.savez_compressed(
        demo_dir / "stc.npz",
        evals=evals.astype(np.float32),
        hi=hi.astype(np.float32),
        lo=lo.astype(np.float32),
        n_high=package["n_high"],
        overlaps=package["overlaps"].astype(np.float32),
        high_ranks=high_ranks,
        features=features.astype(np.float32),
        n_store=n_store,
        dictionary_first=dict_first.astype(np.float32),
        dictionary_second=dict_second.astype(np.float32),
        whitening_evals=white["evals"].astype(np.float32),
        whitening_evecs=white["evecs"].astype(np.float32),
        whitening_inv_scale=white["inv_scale"].astype(np.float32),
        whitening_mean=white["mean"].astype(np.float32),
        n_keep=np.asarray(white["n_keep"]),
        keep_frac=np.asarray(package["keep_frac"]),
        stc_rms=np.asarray(package["stc_rms"]),
        patch_size=np.asarray(PATCH_SIZE),
    )
    (demo_dir / "units.json").write_text(json.dumps(units))
    (demo_dir / "meta.json").write_text(
        json.dumps(
            {
                "experiment": experiment_name,
                "n_keep": int(white["n_keep"]),
                "n_stc_patches": int(package["n_stc_patches"]),
                "stc_rms": float(package["stc_rms"]),
                "source": "STC cache plus whitening",
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {demo_dir}")
    return demo_dir


def load_demo_package(stc_dir=STC_DIR):
    """Load the STC package used by figures and the website."""
    demo_dir = Path(stc_dir) / "demo"
    arrays = np.load(demo_dir / "stc.npz")
    units = json.loads((demo_dir / "units.json").read_text())
    meta = json.loads((demo_dir / "meta.json").read_text())
    return arrays, units, meta


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=STC_DIR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--keep-frac", type=float, default=STC_KEEP_FRAC)
    return parser.parse_args()


def main():
    args = parse_args()
    model, config = load_model(args.checkpoint_dir, device=args.device, seed=args.seed)
    train_patches, _test, _meta = data.get_vh_patches(
        args.data_dir,
        patch_size=PATCH_SIZE,
        stride=int(config["stride"]),
        seed=int(config["seed"]),
        crop=4,
    )
    package = compute_stc(model, train_patches.numpy(), seed=args.seed, keep_frac=args.keep_frac)
    save_stc_package(package, args.out_dir, experiment_name=EXPERIMENT_NAME)


if __name__ == "__main__":
    main()
