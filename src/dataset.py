"""Loading images and splits, shared by all three models.

Only `src/evaluate.py` may load a test split: every other caller gets an
error if it asks for one (see `load_split`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.common import CLASSES, ROOT, load_manifest

DEV_SPLITS = {"train", "val"}
TEST_SPLITS = {"test", "test_own", "test_own2"}
LABEL_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def load_split(split: str, allow_test: bool = False) -> pd.DataFrame:
    """Rows of one split with columns image_path, label, y, part_id, context.

    `allow_test=True` is reserved for src/evaluate.py (final evaluation).
    """
    if split in TEST_SPLITS and not allow_test:
        raise PermissionError(f"split '{split}' is frozen; only src/evaluate.py may load it")
    if split not in DEV_SPLITS | TEST_SPLITS:
        raise ValueError(f"unknown split {split}")
    df = load_manifest()
    df = df[(df["split"] == split) & df["label"].isin(CLASSES)].reset_index(drop=True)
    df["y"] = df["label"].map(LABEL_TO_IDX).astype(int)
    return df[["image_path", "label", "y", "part_id", "bike_id", "context"]]


def open_rgb(image_path: str | Path) -> Image.Image:
    """Open an image upright (EXIF orientation applied) as RGB."""
    with Image.open(ROOT / image_path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def class_weights(y: np.ndarray) -> np.ndarray:
    """'balanced' weights: n_samples / (n_classes * count_c). Same formula as sklearn."""
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    counts[counts == 0] = 1.0
    return len(y) / (len(CLASSES) * counts)
