"""Repo-relative locations for data, the paper checkpoint, and generated files."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoint"
OUTPUT_DIR = ROOT / "outputs"
STC_DIR = OUTPUT_DIR / "stc"
FIGURE_DIR = OUTPUT_DIR / "figures"
WEBSITE_DIR = ROOT / "docs"
WEBSITE_ASSETS = WEBSITE_DIR / "assets" / "slca_jfb_lam0.4"
TRAIN_DIR = OUTPUT_DIR / "train"

PATCH_SIZE = 20
CROP = 4
STRIDE = 10
N_BASIS = 400
SEED = 0
STC_KEEP_FRAC = 1.0
RMS_MIN = 0.2
CRF_C1_LIMIT = 0.55
DEMO_UNITS = [172, 289, 355, 43, 121]
MATCH_UNIT = 172
MATCH_PAIR = 1850
INFER_UNIT = 172
PAPER_CRF_UNITS = [14, 59, 189, 204, 301, 330]
EXPERIMENT_NAME = "dlr0.4_alr0.1_lam0.4_inf150_b400_ep20k_stride10"
