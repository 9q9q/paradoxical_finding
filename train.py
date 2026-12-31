"""Train the paper SLCA model on cropped Van Hateren patches.

Defaults match the website run: 20x20 patches, stride 10, 400 bases,
λ=0.4, ``a_lr=0.1``, ``dict_lr=0.4``, 150 detached LCA steps plus 2 live
steps, seed 0, 20,000 batches of 1024.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import data
import utils
from models import SubspaceSC
from paths import (
    CROP,
    DATA_DIR,
    N_BASIS,
    PATCH_SIZE,
    SEED,
    STRIDE,
    TRAIN_DIR,
)

GRAD_STEPS = 2
EPOCHS = 20000
A_LR = 0.1
DICT_LR = 0.4
PENALTY = 0.4
SLCA_EPS = 1e-8
BATCH_SIZE = 1024
PROBE_N = 256
PLOT_EVERY = 500


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--exp-dir", type=Path, default=TRAIN_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--inf-iter", type=int, default=150)
    parser.add_argument("--n-basis", type=int, default=N_BASIS)
    parser.add_argument("--a-lr", type=float, default=A_LR)
    parser.add_argument("--dict-lr", type=float, default=DICT_LR)
    parser.add_argument("--penalty", type=float, default=PENALTY)
    parser.add_argument("--stride", type=int, default=STRIDE)
    return parser.parse_args()


def make_config(args):
    return {
        "patch_size": PATCH_SIZE,
        "stride": int(args.stride),
        "num": None,
        "include_field": False,
        "crop_top": CROP,
        "crop_left": CROP,
        "field_crop": None,
        "n_basis": int(args.n_basis),
        "rms_contrast": 0.0,
        "inf_iter": int(args.inf_iter),
        "grad_steps": GRAD_STEPS,
        "epochs": int(args.epochs),
        "a_lr": float(args.a_lr),
        "dict_lr": float(args.dict_lr),
        "alpha1": 1.0,
        "penalty": float(args.penalty),
        "slca_eps": SLCA_EPS,
        "sparse_fn": "l1",
        "a_update": "slca",
        "dict_update": "jfb",
        "dict_normalize": "sum_diff",
        "batch_size": BATCH_SIZE,
        "one_batch_per_epoch": True,
        "seed": int(args.seed),
        "device": args.device,
        "whiten": False,
        "dataset": "vh",
    }


def save_ckpt(path, config, epoch_done, losses, dictionary):
    torch.save(
        {
            "config": config,
            "epoch": epoch_done,
            "losses": losses,
            "dictionary": dictionary.detach().cpu(),
        },
        path,
    )


def save_dictionary(path, dictionary):
    first_maps = dictionary.detach()[:, :, 0].t().cpu().clone()
    fig = plt.figure()
    utils.vis_patches(
        first_maps,
        show=False,
        figsize=(8, 8),
        ncol=20,
        pad_value="max",
        title="subspace dictionary (first maps)",
    )
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    config = make_config(args)
    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = exp_dir / "ckpt.pt"
    (exp_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    torch.manual_seed(config["seed"])
    train_patches, test_patches, meta = data.get_vh_patches(
        args.data_dir,
        patch_size=PATCH_SIZE,
        stride=config["stride"],
        seed=config["seed"],
        crop=CROP,
    )
    if not (meta["height"] == 508 and meta["width"] == 508):
        raise RuntimeError(
            f"expected VH 508x508 after a 4px top/left crop, got "
            f"{meta['height']}x{meta['width']}"
        )

    model = SubspaceSC(
        n_features=PATCH_SIZE * PATCH_SIZE,
        n_basis=config["n_basis"],
        inf_iter=config["inf_iter"],
        grad_steps=GRAD_STEPS,
        a_lr=config["a_lr"],
        penalty=config["penalty"],
        dict_lr=config["dict_lr"],
        slca_eps=SLCA_EPS,
        dict_normalize=config["dict_normalize"],
        device=config["device"],
        seed=config["seed"],
    )

    losses = []
    start_epoch = 0
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt.get("config") != config:
            raise RuntimeError(f"checkpoint config does not match this run: {ckpt_path}")
        model.set_dictionary(ckpt["dictionary"])
        losses = list(ckpt["losses"])
        start_epoch = int(ckpt["epoch"])
        print(f"resuming at epoch {start_epoch}", flush=True)

    probe = test_patches[:PROBE_N]
    n_epochs = config["epochs"]
    if start_epoch < n_epochs:
        batches = data.BatchIterator(train_patches, BATCH_SIZE, seed=config["seed"])
        if start_epoch:
            batches.skip(start_epoch)
        print(
            f"training on {config['device']} | λ {config['penalty']} | "
            f"bases {config['n_basis']} | a_lr {config['a_lr']} | "
            f"dict_lr {config['dict_lr']} | "
            f"inf {config['inf_iter']}+{GRAD_STEPS} | epochs {n_epochs} | "
            f"train patches {tuple(train_patches.shape)}",
            flush=True,
        )
        try:
            for epoch in range(start_epoch, n_epochs):
                t0 = time.time()
                loss = model.train_batch(next(batches))
                losses.append(loss)
                save_ckpt(ckpt_path, config, epoch + 1, losses, model.dictionary)
                done = epoch + 1
                if done == 1 or done % PLOT_EVERY == 0 or done == n_epochs:
                    with torch.no_grad():
                        codes, _amp, _angle = model.infer(probe.to(model.device))
                        recon = model.reconstruct(codes)
                        snr = utils.calc_snr_batch(
                            probe.to(model.device), recon
                        ).mean().item()
                    save_dictionary(exp_dir / "dictionary_first.png", model.dictionary)
                    print(
                        f"epoch {done}/{n_epochs} loss {loss:.6g} "
                        f"SNR {snr:.2f} dB sec {time.time() - t0:.2f}",
                        flush=True,
                    )
                elif done % 25 == 0:
                    print(
                        f"epoch {done}/{n_epochs} loss {loss:.6g} "
                        f"sec {time.time() - t0:.2f}",
                        flush=True,
                    )
        except KeyboardInterrupt:
            save_ckpt(ckpt_path, config, len(losses), losses, model.dictionary)
            raise

    torch.save(model.dictionary.detach().cpu(), exp_dir / "Phi.pt")
    np.savetxt(exp_dir / "losses.txt", np.asarray(losses))
    print(f"finished {exp_dir}", flush=True)


if __name__ == "__main__":
    main()
