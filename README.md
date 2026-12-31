# A Paradoxical Finding

Code for "A paradoxical finding regarding response properties of V1 complex cells". (bioaRxiv link to come)

The release trains a subspace sparse-coding model with SLCA inference and Jacobian-free dictionary updates, estimates spike-triggered covariance (STC) features, builds matched-noise partners, and rebuilds the paper figures and [website](https://9q9q.github.io/paradoxical_finding/).

## Setup

The subspace run used Python 3.11. Package versions are pinned in `requirements.txt`.

```bash
pip install -r requirements.txt
```

Place the Van Hateren file `vh.mat` (key `IMAGES`, shape `[H, W, B]`) in `data/`. If it is missing, the loader downloads `IMAGES_Vanhateren.mat` into that folder.

The paper dictionary is in `checkpoint/`. Figures and the website can be rebuilt from that checkpoint without retraining.

## Reproduce

Compute keep-400 STC and the demo package:

```bash
python stc.py --device cuda:0
```

Export the website JSON into `docs/assets/slca_jfb_lam0.4/`:

```bash
python figures/export_website.py --device cuda:0
```

Rebuild the paper figures. Outputs go to `outputs/figures/`:

```bash
python figures/unit289.py
python figures/crf.py --device cuda:0
python figures/gains.py --device cuda:0
python figures/sorted_drives.py --device cuda:0
python figures/bases.py
```

Retrain the model (20,000 batches, seed 0):

```bash
python train.py --device cuda:0 --exp-dir outputs/train
```

Run the unit tests:

```bash
pytest
```

## Layout

- `data.py`: Van Hateren load, 4 px crop, z-score, patchify, train/test split
- `stc.py`: Touryan/Felsen STC
- `stimuli.py`: matched-noise partners
- `models.py` and `train.py`: SLCA training and inference
- `analysis.py`: CRF binning and quadratic gain fits
- `figures/`: the paper-figure scripts and website export
- `utils.py`: local contrast, SNR, binning, and patch-grid helpers
- `docs/`: GitHub Pages site
- `checkpoint/`:`Phi.pt` and `config.json`
- `tests/`: data, STC, stimuli, and SLCA checks
