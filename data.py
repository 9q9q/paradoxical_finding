"""Van Hateren patches for SLCA training and analysis.

``vh.mat`` is already frequency-whitened. The loader drops
the top rows and left columns that carry the whitening border, z-scores the
cropped images, and cuts square patches. Stimulus matching lives in
``stimuli``.
"""

import os
from pathlib import Path

import torch
from scipy.io import loadmat
from torch.utils.data import DataLoader, TensorDataset

from paths import CROP, DATA_DIR, PATCH_SIZE, SEED, STRIDE
from utils import adjust_contrast, global_contrast

__all__ = [
    "BatchIterator",
    "adjust_contrast",
    "get_vh_patches",
    "global_contrast",
]

_VH_MAT_NAMES = ("vh.mat", "IMAGES_Vanhateren.mat")
_VH_DOWNLOAD_URL = (
    "https://github.com/yubeic/Sparse-Coding/raw/master/Data/IMAGES_Vanhateren.mat"
)


def _normalize_images(images):
    """Global mean 0, std 1 over the full image tensor."""
    return (images - images.mean()) / images.std().clamp_min(1e-8)


def _resolve_vh_mat(root):
    """Return a Van Hateren ``.mat`` under ``root``, downloading if needed."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for name in _VH_MAT_NAMES:
        candidate = root / name
        if candidate.exists() and candidate.stat().st_size > 1000:
            return candidate

    dest = root / "IMAGES_Vanhateren.mat"
    print(f"Downloading Van Hateren images → {dest}")
    rc = os.system(f"wget -O {dest} {_VH_DOWNLOAD_URL}")
    if rc != 0 or not dest.exists() or dest.stat().st_size < 1000:
        raise FileNotFoundError(
            "Could not find or download Van Hateren mat. Place vh.mat "
            f"(key 'IMAGES', shape [H,W,B]) under {root}."
        )
    try:
        loadmat(str(dest))
    except Exception as exc:
        dest.unlink()
        raise FileNotFoundError(
            f"Downloaded file is not a valid .mat ({exc}). "
            f"Place a valid vh.mat under {root}."
        ) from exc
    return dest


def load_vh_images(root=DATA_DIR):
    """Load Van Hateren images as ``[B, 1, H, W]`` float32."""
    mat_path = _resolve_vh_mat(root)
    raw = loadmat(str(mat_path))
    if "IMAGES" not in raw:
        raise KeyError(f"{mat_path} missing 'IMAGES' key; has {list(raw)}")
    images = torch.tensor(raw["IMAGES"])
    if images.dim() != 3:
        raise ValueError(f"Expected IMAGES [H,W,B], got {tuple(images.shape)}")
    height, width, n_images = images.shape
    print(f"Van Hateren | loaded {mat_path} | {n_images} images of {height}x{width}")
    images = images.permute(2, 0, 1).unsqueeze(1).contiguous()
    return images.to(torch.float32)


def crop_top_left(images, crop=CROP):
    """Drop the top ``crop`` rows and left ``crop`` columns."""
    if crop <= 0:
        return images
    if images.dim() != 4:
        raise ValueError(f"expected [B,C,H,W], got {tuple(images.shape)}")
    _, _, height, width = images.shape
    if height <= crop or width <= crop:
        raise ValueError(f"crop={crop} too large for images of size {height}x{width}")
    return images[:, :, crop:, crop:].contiguous()


def patchify(images, patch_size=PATCH_SIZE, stride=STRIDE):
    """Return patches ``[N, 1, P, P]`` via unfold."""
    batch, channels, _, _ = images.shape
    unfolded = torch.nn.functional.unfold(
        images, kernel_size=patch_size, stride=stride
    )
    return unfolded.transpose(1, 2).reshape(
        batch * unfolded.shape[-1], channels, patch_size, patch_size
    )


def patches_from_images(images, patch_size=PATCH_SIZE, stride=STRIDE, crop=CROP):
    """Crop, z-score, and patchify one image stack.

    Returns flattened patches ``[N, P*P]`` and a metadata dict.
    """
    raw_h, raw_w = int(images.shape[-2]), int(images.shape[-1])
    cropped = crop_top_left(images, crop=crop)
    print(
        f"vh | cropped top/left {crop}px → "
        f"{cropped.shape[0]} images of {cropped.shape[-2]}x{cropped.shape[-1]}"
    )
    cropped = _normalize_images(cropped)
    patches = patchify(cropped, patch_size=patch_size, stride=stride)
    flat = patches.reshape(patches.shape[0], -1).contiguous()
    meta = {
        "raw_height": raw_h,
        "raw_width": raw_w,
        "height": int(cropped.shape[-2]),
        "width": int(cropped.shape[-1]),
        "crop": int(crop),
        "n_images": int(cropped.shape[0]),
        "n_patches": int(flat.shape[0]),
    }
    return flat, meta


def split_patches(flat, seed=SEED, train_frac=0.9, num=None):
    """Shuffle patches and split into train and test tensors."""
    torch.manual_seed(seed)
    n_total = flat.shape[0]
    perm = torch.randperm(n_total)
    if num is not None:
        perm = perm[: int(num)]
    selected = flat[perm]
    n_sel = selected.shape[0]
    n_train = max(1, int(round(train_frac * n_sel)))
    if n_train >= n_sel:
        n_train = max(1, n_sel - 1) if n_sel > 1 else 1
    train_features = selected[:n_train].contiguous()
    test_features = selected[n_train:].contiguous()
    if test_features.numel() == 0:
        test_features = train_features[:1].clone()
    return train_features, test_features, n_total, n_sel


def get_vh_patches(
    root=DATA_DIR,
    patch_size=PATCH_SIZE,
    stride=STRIDE,
    num=None,
    seed=SEED,
    train_frac=0.9,
    crop=CROP,
):
    """Load cropped Van Hateren patches, flattened to ``[N, P*P]``.

    Returns train patches, test patches, and metadata. Patches stay on CPU.
    """
    torch.manual_seed(seed)
    flat, image_meta = patches_from_images(
        load_vh_images(root), patch_size, stride, crop
    )
    train_features, test_features, n_total, n_sel = split_patches(
        flat, seed=seed, train_frac=train_frac, num=num
    )
    meta = {
        "dataset": "vh",
        "patch_size": patch_size,
        "stride": stride,
        "crop_top": crop,
        "crop_left": crop,
        "raw_height": image_meta["raw_height"],
        "raw_width": image_meta["raw_width"],
        "height": image_meta["height"],
        "width": image_meta["width"],
        "n_total": n_total,
        "n_selected": n_sel,
        "n_train": train_features.shape[0],
        "n_test": test_features.shape[0],
        "input_dim": patch_size * patch_size,
        "n_images": image_meta["n_images"],
        "n_vh_patches": image_meta["n_patches"],
        "vh": image_meta,
    }
    print(
        f"vh patches | P={patch_size} stride={stride} | "
        f"vh={image_meta['n_patches']} | total={n_total} selected={n_sel} | "
        f"train={meta['n_train']} test={meta['n_test']} | dim={meta['input_dim']}"
    )
    return train_features, test_features, meta


def make_loader(features, batch_size, seed=SEED, drop_last=True):
    """Shuffled DataLoader whose batch order is fixed by ``seed``."""
    features = features.contiguous()
    n_samples = features.shape[0]
    batch_size = min(int(batch_size), n_samples)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        TensorDataset(features),
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last and n_samples > batch_size,
        generator=generator,
    )


class BatchIterator(object):
    """``next(iterator)`` returns the next training batch, reshuffling at the end."""

    def __init__(self, features, batch_size, seed=SEED):
        self.loader = make_loader(features, batch_size, seed=seed)
        self._iterator = iter(self.loader)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            batch = next(self._iterator)
        except StopIteration:
            self._iterator = iter(self.loader)
            batch = next(self._iterator)
        return batch[0]

    def skip(self, n_batches):
        """Drop batches so a resumed run continues at the same position."""
        for _ in range(int(n_batches)):
            next(self)
