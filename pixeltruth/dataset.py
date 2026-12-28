"""Pairing, splitting and loading of the DEFACTO copy-move subset."""
from __future__ import annotations

import os
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from . import config


def build_pairs(img_dir: str, mask_dir: str) -> pd.DataFrame:
    """Pair every image in ``img_dir`` with its mask in ``mask_dir``.

    The DEFACTO copy-move release keeps images as .tif and probe masks as
    .jpg, matched on the file stem.
    """
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"image directory not found: {img_dir}")
    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"mask directory not found: {mask_dir}")

    rows: List[Tuple[str, str]] = []
    for name in sorted(os.listdir(img_dir)):
        stem = os.path.splitext(name)[0]
        mask_path = os.path.join(mask_dir, stem + ".jpg")
        if os.path.exists(mask_path):
            rows.append((os.path.join(img_dir, name), mask_path))

    if not rows:
        raise RuntimeError(
            f"no image/mask pairs found: no file in {img_dir} has a matching "
            f"mask in {mask_dir}"
        )
    return pd.DataFrame(rows, columns=["image", "mask"])


def split_pairs(
    df: pd.DataFrame,
    val_size: float = 0.2,
    train_fraction: float = 0.7,
    val_fraction: float = 0.7,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce the notebook split.

    The data was split 80/20 and then each side was subsampled to 70%, which
    is what gave 10,188 training and 2,547 validation pairs out of 18,194.
    Pass ``train_fraction=1.0, val_fraction=1.0`` to use every pair.
    """
    train_df, val_df = train_test_split(df, test_size=val_size, random_state=seed)
    if train_fraction < 1.0:
        train_df = train_df.sample(frac=train_fraction, random_state=seed)
    if val_fraction < 1.0:
        val_df = val_df.sample(frac=val_fraction, random_state=seed)
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


class CopyMoveDataset(Dataset):
    """RGB image and binary mask, both resized to ``image_size``."""

    def __init__(self, df: pd.DataFrame, image_size: int = config.IMG_SIZE):
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.mean = np.array(config.MEAN, dtype=np.float32)
        self.std = np.array(config.STD, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        img_path = self.df.iloc[idx]["image"]
        mask_path = self.df.iloc[idx]["mask"]

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))
        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        image = np.transpose(image, (2, 0, 1))

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"could not read mask: {mask_path}")
        mask = cv2.resize(
            mask,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_NEAREST,
        )
        mask = (mask >= config.MASK_THRESHOLD).astype(np.float32)
        mask = np.expand_dims(mask, axis=0)

        return (
            torch.tensor(image, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32),
        )
