"""Export the SLCA website JSON from the paper checkpoint and STC package.

Section 1 reads the saved STC package. Section 2 builds matched pairs from
those STC features. Section 3 records STC-matched inference traces for each
demo unit. Defaults are the website units 172, 289, 355, 43, and 121.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analysis
import data
from models import infer_amplitudes, inference_steps, load_model
from paths import (
    CHECKPOINT_DIR,
    CRF_C1_LIMIT,
    DATA_DIR,
    DEMO_UNITS,
    EXPERIMENT_NAME,
    INFER_UNIT,
    MATCH_PAIR,
    MATCH_UNIT,
    PATCH_SIZE,
    RMS_MIN,
    SEED,
    STC_DIR,
    WEBSITE_ASSETS,
)
from stc import load_demo_package
from stimuli import (
    complete_basis,
    feature_contrast,
    match_partner,
    orthonormal_pair,
    rms_rows,
)

N_SPECTRUM = 40
ROUND = 6
N_GALLERY = 8
N_CRF_BINS = 10
INFER_ACTIVE_AMP = 0.4
INFER_BAR_COUNT = 24


def _round_list(values):
    return np.round(np.asarray(values, dtype=np.float64), ROUND).tolist()


def export_stc(stc_dir, out_dir, units_wanted):
    arrays, units, meta = load_demo_package(stc_dir)
    payload_units = []
    for unit_id in units_wanted:
        record = units[unit_id]
        n_store = int(arrays["n_store"][unit_id])
        high_ranks = [
            int(rank) for rank in arrays["high_ranks"][unit_id] if int(rank) >= 0
        ]
        payload_units.append(
            {
                "id": unit_id,
                "nHigh": int(arrays["n_high"][unit_id]),
                "overlap": round(float(arrays["overlaps"][unit_id]), ROUND),
                "highRanks": high_ranks,
                "mapLimit": round(float(record["map_limit"]), ROUND),
                "dictFirst": _round_list(arrays["dictionary_first"][:, unit_id]),
                "dictSecond": _round_list(arrays["dictionary_second"][:, unit_id]),
                "stc": [
                    _round_list(arrays["features"][unit_id, index])
                    for index in range(n_store)
                ],
                "evals": _round_list(arrays["evals"][unit_id, :N_SPECTRUM]),
                "hi": _round_list(arrays["hi"][unit_id, :N_SPECTRUM]),
                "lo": _round_list(arrays["lo"][unit_id, :N_SPECTRUM]),
            }
        )
    payload = {
        "experiment": EXPERIMENT_NAME,
        "nKeep": int(arrays["n_keep"]),
        "stcRms": round(float(arrays["stc_rms"]), ROUND),
        "nStcPatches": int(meta["n_stc_patches"]),
        "unitIds": list(units_wanted),
        "whiteningEvals": _round_list(arrays["whitening_evals"]),
        "units": payload_units,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stc.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {out_path} | units {list(units_wanted)}")
    return payload


def _held_out_patches(data_dir, config):
    _train, test_patches, _meta = data.get_vh_patches(
        data_dir,
        patch_size=PATCH_SIZE,
        stride=int(config["stride"]),
        seed=int(config["seed"]),
        crop=4,
    )
    native = test_patches.numpy().astype(np.float64)
    return native[rms_rows(native) >= RMS_MIN]


def pick_gallery(patches, basis, rng):
    """Pick matched pairs spanning the plotted CRF contrast range."""
    c1 = feature_contrast(patches, basis[0])
    rms = rms_rows(patches)
    peak = np.max(np.abs(patches), axis=1)
    eligible = (
        (rms >= 0.70)
        & (rms <= 1.10)
        & (peak <= 4.2)
        & (np.abs(c1) <= CRF_C1_LIMIT)
    )
    if int(np.count_nonzero(eligible)) < N_GALLERY:
        raise RuntimeError("not enough similar-RMS patches for the gallery")
    target_rms = float(np.median(rms[eligible]))
    targets = np.linspace(float(c1[eligible].min()), float(c1[eligible].max()), N_GALLERY)
    chosen = []
    used = set()
    for target in targets:
        candidates = []
        for index in np.argsort(np.abs(c1 - target)):
            if int(index) in used or not bool(eligible[index]):
                continue
            if candidates and abs(float(c1[index] - target)) > 0.06:
                break
            image = patches[index]
            partner, locked, _coeffs = match_partner(image, basis, 2, rng)
            residual = float(np.mean(image ** 2) - np.sum(np.square(locked)))
            if residual < 0:
                continue
            if abs(float(locked[0])) > CRF_C1_LIMIT:
                continue
            display_peak = max(
                float(np.max(np.abs(image))), float(np.max(np.abs(partner)))
            )
            if display_peak > 4.2:
                continue
            candidates.append(
                {
                    "index": int(index),
                    "peak": display_peak,
                    "rms_gap": abs(float(rms[index]) - target_rms),
                    "natural": _round_list(image),
                    "partner": _round_list(partner),
                    "contrast": round(float(locked[0]), ROUND),
                    "c1": round(float(locked[0]), ROUND),
                    "c2": round(float(locked[1]), ROUND),
                    "rms": round(float(rms_rows(image)), ROUND),
                }
            )
            if len(candidates) >= 16:
                break
        if not candidates:
            raise RuntimeError("could not find a matched gallery pair")
        found = min(
            candidates,
            key=lambda item: (abs(item["c1"] - target), item["rms_gap"], item["peak"]),
        )
        found.pop("rms_gap")
        used.add(found["index"])
        found.pop("index")
        found.pop("peak")
        chosen.append(found)
    chosen.sort(key=lambda item: item["contrast"])
    return chosen


def export_match(stc_dir, data_dir, config, out_dir, seed, match_unit, match_pair):
    arrays, _units, _meta = load_demo_package(stc_dir)
    patches = _held_out_patches(data_dir, config)
    image = patches[match_pair]
    feat0, feat1 = orthonormal_pair(
        arrays["features"][match_unit, 0],
        arrays["features"][match_unit, 1],
    )
    basis = complete_basis(
        np.stack([feat0, feat1]), np.random.default_rng(seed + int(match_unit))
    )
    match_rng = np.random.default_rng(seed + 1000 + int(match_unit))
    partner, _locked, coeffs = match_partner(image, basis, 2, match_rng)
    locked = PATCH_SIZE * (coeffs[0] * feat0 + coeffs[1] * feat1)
    gallery = pick_gallery(
        patches, basis, np.random.default_rng(seed + 2000 + int(match_unit))
    )
    payload = {
        "unitId": match_unit,
        "pairIndex": match_pair,
        "natural": _round_list(image),
        "stc1": _round_list(feat0),
        "stc2": _round_list(feat1),
        "c1": round(float(coeffs[0]), ROUND),
        "c2": round(float(coeffs[1]), ROUND),
        "rms": round(float(rms_rows(image)), ROUND),
        "bases": [_round_list(row) for row in basis],
        "coeffs": _round_list(coeffs),
        "locked": _round_list(locked),
        "partner": _round_list(partner),
        "gallery": gallery,
    }
    out_path = Path(out_dir) / "match.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {out_path} | unit {match_unit} pair {match_pair}")
    return payload


def _finite_or_none(values):
    out = []
    for value in np.asarray(values, dtype=np.float64):
        out.append(None if not np.isfinite(value) else round(float(value), ROUND))
    return out


def _binned_curve(contrast, response):
    centers, mean, sem = analysis.binned_crf(
        torch.tensor(contrast, dtype=torch.float32),
        torch.tensor(response, dtype=torch.float32),
        n_bins=N_CRF_BINS,
    )
    return {
        "c1": _finite_or_none(centers),
        "mean": _finite_or_none(mean),
        "sem": _finite_or_none(np.nan_to_num(np.asarray(sem, dtype=np.float64), nan=0.0)),
    }


def export_crf(model, stc_dir, data_dir, config, out_dir, units_wanted, seed):
    arrays, _units, _meta = load_demo_package(stc_dir)
    natural_all = _held_out_patches(data_dir, config)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    payload_units = []
    for unit_id in units_wanted:
        feat0, feat1 = orthonormal_pair(
            arrays["features"][unit_id, 0],
            arrays["features"][unit_id, 1],
        )
        basis = complete_basis(
            np.stack([feat0, feat1]), np.random.default_rng(seed + int(unit_id))
        )
        match_rng = np.random.default_rng(seed + 1000 + int(unit_id))
        partners = []
        for image in natural_all:
            partner, _locked, _coeffs = match_partner(image, basis, 2, match_rng)
            partners.append(partner)
        partners = np.stack(partners)
        c1 = feature_contrast(natural_all, feat0)
        keep = np.abs(c1) <= CRF_C1_LIMIT
        natural = natural_all[keep]
        partners = partners[keep]
        c1 = c1[keep]
        n_pairs = int(natural.shape[0])
        amp = infer_amplitudes(model, np.concatenate([natural, partners], axis=0))
        amp_nat = amp[:n_pairs, unit_id]
        amp_rand = amp[n_pairs:, unit_id]
        payload_units.append(
            {
                "unitId": int(unit_id),
                "nPairs": n_pairs,
                "natural": _binned_curve(c1, amp_nat),
                "matched": _binned_curve(c1, amp_rand),
            }
        )
        print(
            f"unit {unit_id} | pairs {n_pairs} | "
            f"nat mean {amp_nat.mean():.3f} | matched mean {amp_rand.mean():.3f}"
        )
    payload = {"units": payload_units}
    out_path = Path(out_dir) / "crf.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"wrote {out_path} | units {[unit['unitId'] for unit in payload_units]}")
    return payload


def _subspace_drive(model, images):
    """Project each image onto the two maps of every unit."""
    return torch.einsum("bf,fkd->bkd", images, model.dictionary)


def _feedforward(model, images):
    return _subspace_drive(model, images).norm(dim=-1)


def _inhibition(model, images, codes, unit_id):
    drive = _subspace_drive(model, images)
    direction = drive / drive.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    other = codes.clone()
    other[:, unit_id] = 0
    other_recon = model.reconstruct(other)
    other_drive = _subspace_drive(model, other_recon)
    return (direction * other_drive).sum(dim=-1)[:, unit_id]


def _trace_slca(model, images, unit_id):
    data_t = images.to(model.device)
    drive, gram = model._slca_drive(data_t)
    membrane = torch.zeros(
        data_t.shape[0], 2 * model.n_basis, device=model.device, dtype=drive.dtype
    )

    def snapshot():
        codes, amp, phi = model._codes_from_membrane(membrane)
        recon = model.reconstruct(codes)
        residual = data_t - recon
        other = amp.sum(dim=1) - amp[:, unit_id]
        return {
            "recon": recon.detach().cpu(),
            "residual": residual.detach().cpu(),
            "amp": amp[:, unit_id].detach().cpu(),
            "inhib": _inhibition(model, data_t, codes, unit_id).detach().cpu(),
            "otherAmp": other.detach().cpu(),
            "amps": amp.detach().cpu(),
            "phis": phi.detach().cpu(),
        }

    frames = [snapshot()]
    with torch.no_grad():
        for _step in range(inference_steps(model)):
            membrane = model._slca_u_step(membrane, drive, gram)
            frames.append(snapshot())
    return frames


def _pack_trace(frames, row):
    return {
        "recon": [_round_list(frame["recon"][row]) for frame in frames],
        "residual": [_round_list(frame["residual"][row]) for frame in frames],
        "amp": _round_list([float(frame["amp"][row]) for frame in frames]),
        "inhib": _round_list([float(frame["inhib"][row]) for frame in frames]),
        "otherAmp": _round_list([float(frame["otherAmp"][row]) for frame in frames]),
        "amps": [_round_list(frame["amps"][row]) for frame in frames],
        "phis": [_round_list(frame["phis"][row]) for frame in frames],
    }


def _ranked_ids(drives, unit_id, count):
    rest = sorted(
        (index for index in range(len(drives)) if index != unit_id),
        key=lambda index: drives[index],
        reverse=True,
    )
    return [unit_id] + rest[: count - 1]


def _infer_codes(model, images, seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    codes = []
    amps = []
    for start in range(0, images.shape[0], 1024):
        unit_codes, amp, _angle = model.infer(images[start : start + 1024])
        codes.append(unit_codes)
        amps.append(amp)
    return torch.cat(codes), torch.cat(amps)


def _inhibition_rows(model, images, codes, unit_id):
    values = []
    for start in range(0, images.shape[0], 1024):
        values.append(
            _inhibition(
                model,
                images[start : start + 1024],
                codes[start : start + 1024],
                unit_id,
            )
            .detach()
            .cpu()
        )
    return torch.cat(values).numpy()


def _pick_infer_examples(c1, nat, rnd, inhib_nat, inhib_rand):
    abs_c1 = np.abs(c1)
    active = nat >= INFER_ACTIVE_AMP
    in_crf = abs_c1 <= CRF_C1_LIMIT
    target = float(np.median(abs_c1[active])) if np.any(active) else float(np.median(abs_c1))
    typical_pool = np.flatnonzero(active & in_crf & (rnd > nat))
    if typical_pool.size == 0:
        typical_pool = np.flatnonzero(in_crf)
    typical = typical_pool[np.argsort(np.abs(abs_c1[typical_pool] - target))]
    strong_pool = np.flatnonzero(active & in_crf & (rnd > nat) & (inhib_nat > inhib_rand))
    if strong_pool.size == 0:
        strong_pool = np.arange(c1.size)
    strong = strong_pool[np.argsort(-(inhib_nat - inhib_rand)[strong_pool])]
    weak_pool = np.flatnonzero(active & in_crf & (rnd >= nat))
    if weak_pool.size == 0:
        weak_pool = np.flatnonzero(active & in_crf)
    weak = weak_pool[np.argsort(inhib_nat[weak_pool])]
    return [
        ("typical contrast", typical),
        ("strong inhibition", strong),
        ("weak inhibition", weak),
    ]


def _pair_final_stats(model, targets, random_stim, pair_index, seed, unit_id):
    pair = torch.stack([targets[pair_index], random_stim[pair_index]], dim=0)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    codes, amp, _angle = model.infer(pair)
    inhib = _inhibition(model, pair, codes, unit_id).detach().cpu().numpy()
    return {
        "nat": float(amp[0, unit_id]),
        "rnd": float(amp[1, unit_id]),
        "inhibNat": float(inhib[0]),
        "inhibRand": float(inhib[1]),
    }


def _choose_verified_examples(
    model, targets, random_stim, ranked, seed, unit_id, fallback_weak=None
):
    chosen = []
    used = set()
    checks = {
        "typical contrast": lambda stats: stats["nat"] >= 0.3 and stats["rnd"] > stats["nat"],
        "strong inhibition": lambda stats: (
            stats["nat"] >= 0.3
            and stats["rnd"] > stats["nat"]
            and stats["inhibNat"] > stats["inhibRand"]
        ),
        "weak inhibition": lambda stats: stats["nat"] >= 0.3 and stats["inhibNat"] <= 0.25,
    }

    def first_match(candidates, label):
        for pair_index in candidates:
            pair_index = int(pair_index)
            if pair_index in used:
                continue
            stats = _pair_final_stats(
                model, targets, random_stim, pair_index, seed, unit_id
            )
            if checks[label](stats):
                return pair_index
        return None

    for label, candidates in ranked:
        picked = first_match(candidates, label)
        if picked is None and label == "weak inhibition" and fallback_weak is not None:
            picked = first_match(fallback_weak, label)
        if picked is None:
            raise RuntimeError(f"could not find a displayed pair for {label}")
        used.add(picked)
        chosen.append((label, picked))
    return chosen


def _pack_example(
    model, natural, partners, targets, random_stim, c1, c2, pair_index, label, seed, unit_id
):
    pair = torch.stack([targets[pair_index], random_stim[pair_index]], dim=0)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    frames = _trace_slca(model, pair, unit_id)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    _codes, amp_pair, _angle = model.infer(pair)
    final_nat = float(frames[-1]["amp"][0])
    final_rand = float(frames[-1]["amp"][1])
    if (
        abs(final_nat - float(amp_pair[0, unit_id])) > 1e-4
        or abs(final_rand - float(amp_pair[1, unit_id])) > 1e-4
    ):
        raise RuntimeError("traced inference does not match model.infer")
    return {
        "id": label.replace(" ", "-"),
        "label": label,
        "pairIndex": int(pair_index),
        "c1": round(float(c1[pair_index]), ROUND),
        "c2": round(float(c2[pair_index]), ROUND),
        "rms": round(float(rms_rows(natural[pair_index])), ROUND),
        "natural": _round_list(natural[pair_index]),
        "matched": _round_list(partners[pair_index]),
        "naturalDrive": _round_list(_feedforward(model, pair[:1])[0].detach().cpu()),
        "matchedDrive": _round_list(_feedforward(model, pair[1:])[0].detach().cpu()),
        "naturalTrace": _pack_trace(frames, 0),
        "matchedTrace": _pack_trace(frames, 1),
        "finalNat": final_nat,
        "finalRand": final_rand,
    }


def _export_infer_unit(model, natural, arrays, unit_id, seed):
    feat0, feat1 = orthonormal_pair(
        arrays["features"][unit_id, 0],
        arrays["features"][unit_id, 1],
    )
    basis = complete_basis(
        np.stack([feat0, feat1]), np.random.default_rng(seed + int(unit_id))
    )
    match_rng = np.random.default_rng(seed + 1000 + int(unit_id))
    partners = []
    locked = []
    for image in natural:
        partner, locked_coeffs, _coeffs = match_partner(image, basis, 2, match_rng)
        partners.append(partner)
        locked.append(locked_coeffs)
    partners = np.stack(partners)
    locked = np.stack(locked)
    targets = torch.tensor(natural, dtype=torch.float32, device=model.device)
    random_stim = torch.tensor(partners, dtype=torch.float32, device=model.device)
    c1 = locked[:, 0]
    c2 = locked[:, 1]
    z_nat, amp_nat = _infer_codes(model, targets, seed)
    z_rand, amp_rand = _infer_codes(model, random_stim, seed)
    nat = amp_nat[:, unit_id].detach().cpu().numpy()
    rnd = amp_rand[:, unit_id].detach().cpu().numpy()
    inhib_nat = _inhibition_rows(model, targets, z_nat, unit_id)
    inhib_rand = _inhibition_rows(model, random_stim, z_rand, unit_id)
    ranked = _pick_infer_examples(c1, nat, rnd, inhib_nat, inhib_rand)
    fallback_weak = np.flatnonzero((nat >= INFER_ACTIVE_AMP) & (np.abs(c1) <= CRF_C1_LIMIT))
    fallback_weak = fallback_weak[np.argsort(inhib_nat[fallback_weak])]
    chosen = _choose_verified_examples(
        model, targets, random_stim, ranked, seed, unit_id, fallback_weak
    )
    examples = []
    needed = set()
    for label, pair_index in chosen:
        example = _pack_example(
            model, natural, partners, targets, random_stim, c1, c2,
            pair_index, label, seed, unit_id,
        )
        needed.update(_ranked_ids(example["naturalDrive"], unit_id, INFER_BAR_COUNT))
        needed.update(_ranked_ids(example["matchedDrive"], unit_id, INFER_BAR_COUNT))
        examples.append(example)
    return {
        "unitId": int(unit_id),
        "nSteps": inference_steps(model),
        "examples": [
            {key: value for key, value in example.items() if key not in ("finalNat", "finalRand")}
            for example in examples
        ],
        "dictFirst": {
            str(dict_id): _round_list(model.dictionary[:, dict_id, 0].detach().cpu())
            for dict_id in sorted(needed)
        },
        "dictSecond": {
            str(dict_id): _round_list(model.dictionary[:, dict_id, 1].detach().cpu())
            for dict_id in sorted(needed)
        },
        "_examples": examples,
    }


def export_infer(model, stc_dir, data_dir, config, out_dir, units_wanted, infer_unit, seed):
    natural = _held_out_patches(data_dir, config)
    arrays, _units, _meta = load_demo_package(stc_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for unit_id in units_wanted:
        payload = _export_infer_unit(model, natural, arrays, unit_id, seed)
        examples = payload.pop("_examples")
        out_path = out_dir / f"infer_{unit_id}.json"
        out_path.write_text(json.dumps(payload, separators=(",", ":")))
        for example in examples:
            print(
                f"wrote {out_path} | unit {unit_id} | {example['label']} pair {example['pairIndex']} | "
                f"c1 {example['c1']:.3f} | final amp natural {example['finalNat']:.3f} "
                f"matched {example['finalRand']:.3f}"
            )
    index = {"unitIds": list(units_wanted), "defaultUnit": infer_unit}
    index_path = out_dir / "infer.json"
    index_path.write_text(json.dumps(index, separators=(",", ":")))
    print(f"wrote {index_path} | units {list(units_wanted)}")
    return index


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--stc-dir", type=Path, default=STC_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=WEBSITE_ASSETS)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main():
    args = parse_args()
    model, config = load_model(args.checkpoint_dir, device=args.device, seed=args.seed)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    export_stc(args.stc_dir, args.out_dir, DEMO_UNITS)
    export_match(
        args.stc_dir, args.data_dir, config, args.out_dir, args.seed, MATCH_UNIT, MATCH_PAIR
    )
    export_crf(model, args.stc_dir, args.data_dir, config, args.out_dir, DEMO_UNITS, args.seed)
    export_infer(
        model, args.stc_dir, args.data_dir, config, args.out_dir, DEMO_UNITS, INFER_UNIT, args.seed
    )


if __name__ == "__main__":
    main()
