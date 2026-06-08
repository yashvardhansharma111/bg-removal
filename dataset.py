"""Unified dataset for clothing + person foreground segmentation.

This module expects datasets to have already been preprocessed into a flat
layout::

    <root>/
        images/
            sample_001.jpg
            sample_002.jpg
            ...
        masks/
            sample_001.png   # 8-bit PNG, 0 = background, 255 = foreground
            sample_002.png
            ...

Use ``prepare_data.py`` to convert raw Supervisely / DeepFashion / ModaNet
exports into this layout. Multiple roots can be combined by passing a list.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# ImageNet statistics — IS-Net was pretrained with these.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Sample:
    image_path: Path
    mask_path: Path


def _index_root(root: Path) -> list[Sample]:
    """Pair ``images/<stem>.*`` with ``masks/<stem>.png`` under ``root``."""
    img_dir, mask_dir = root / "images", root / "masks"
    if not img_dir.is_dir() or not mask_dir.is_dir():
        raise FileNotFoundError(f"{root} must contain 'images/' and 'masks/' folders")

    masks_by_stem = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() == ".png"}
    samples: list[Sample] = []
    for img_path in img_dir.iterdir():
        if img_path.suffix.lower() not in IMG_EXTS:
            continue
        mp = masks_by_stem.get(img_path.stem)
        if mp is not None:
            samples.append(Sample(img_path, mp))
    return samples


class BgRemovalDataset(Dataset):
    """Foreground-vs-background segmentation dataset.

    Parameters
    ----------
    roots:
        One or more dataset roots, each laid out as described in this module's
        docstring.
    image_size:
        Square resize target. IS-Net's reference resolution is 1024 but 512 is
        a reasonable default for fine-tuning on a single GPU.
    augment:
        If True, applies random horizontal flip + small color jitter. Disable
        for the validation split.
    """

    def __init__(
        self,
        roots: Sequence[str | Path],
        image_size: int = 512,
        augment: bool = False,
    ):
        if isinstance(roots, (str, Path)):
            roots = [roots]
        self.image_size = image_size
        self.augment = augment

        self.samples: list[Sample] = []
        for r in roots:
            self.samples.extend(_index_root(Path(r)))
        if not self.samples:
            raise RuntimeError(f"no (image, mask) pairs found under {list(roots)}")

    # ------------------------------------------------------------------
    # Augmentation helpers
    # ------------------------------------------------------------------

    def _color_jitter(self, img: np.ndarray) -> np.ndarray:
        # Cheap brightness/contrast jitter in float space.
        alpha = 1.0 + random.uniform(-0.15, 0.15)  # contrast
        beta = random.uniform(-0.05, 0.05)         # brightness
        return np.clip(img * alpha + beta, 0.0, 1.0)

    def _augment(self, img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if random.random() < 0.5:
            img = img[:, ::-1, :].copy()
            mask = mask[:, ::-1].copy()
        if random.random() < 0.5:
            img = self._color_jitter(img)
        return img, mask

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[idx]

        img = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"failed to read image: {s.image_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"failed to read mask: {s.mask_path}")

        # Resize: bilinear for image, nearest for mask to preserve binarity.
        img = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        img = img.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)  # binarize

        if self.augment:
            img, mask = self._augment(img, mask)

        # Normalize and reorder to CHW.
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(img.transpose(2, 0, 1)).contiguous()
        mask_t = torch.from_numpy(mask).unsqueeze(0).contiguous()  # (1, H, W)

        return img_t, mask_t


def build_dataloaders(
    roots: Sequence[str | Path],
    image_size: int = 512,
    batch_size: int = 8,
    num_workers: int = 4,
    val_split: float = 0.2,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Build train / validation dataloaders with an 80/20 split by default."""
    full = BgRemovalDataset(roots, image_size=image_size, augment=False)

    n = len(full)
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    cut = int(n * (1.0 - val_split))
    train_idx, val_idx = indices[:cut], indices[cut:]

    # Two views over the same sample list — augmentation only on the train view.
    train_ds = BgRemovalDataset(roots, image_size=image_size, augment=True)
    val_ds = BgRemovalDataset(roots, image_size=image_size, augment=False)
    train_ds.samples = [full.samples[i] for i in train_idx]
    val_ds.samples = [full.samples[i] for i in val_idx]

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader
