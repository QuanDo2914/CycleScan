"""Grouped k-fold cross-validation over the development pool (train + val).

Used by the v2 experiments for model selection. The validation set alone is
small (pedal has 6 installed val photos), so choosing on it is noisy. Here
every train/val image is predicted exactly once by a model that did not see
its group, and configurations are compared on those out-of-fold (OOF)
predictions.

- Folds are grouped: photographer groups, merged with their pHash
  near-duplicates (same grouping as src/split.py), never straddle folds.
- Folds are stratified by class (StratifiedGroupKFold, fixed seed).
- The selection score is macro-F1 on the OOF predictions of INSTALLED images
  only, because the test sets contain installed photos only. Isolated photos
  are still used for training inside every fold.

The test splits are never loaded here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.dataset import load_split
from src.metrics import basic_metrics


def load_dev() -> pd.DataFrame:
    """Train + val rows (the development pool) with a `group` column."""
    from src.split import build_groups, compute_phashes, near_duplicate_pairs

    dev = pd.concat([load_split("train"), load_split("val")], ignore_index=True)
    pairs = near_duplicate_pairs(compute_phashes(list(dev["image_path"])), threshold=6)
    dev["group"] = build_groups(dev, pairs).to_numpy()
    return dev


def make_folds(dev: pd.DataFrame, k: int, seed: int) -> np.ndarray:
    """Fold index (0..k-1) for every dev row."""
    folds = np.full(len(dev), -1)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, held) in enumerate(sgkf.split(np.zeros(len(dev)), dev["y"], dev["group"])):
        folds[held] = f
    assert (folds >= 0).all()
    return folds


def check_folds(dev: pd.DataFrame, folds: np.ndarray) -> None:
    """No group may appear in two folds."""
    per_group = pd.Series(folds).groupby(dev["group"].to_numpy()).nunique()
    if (per_group > 1).any():
        raise AssertionError(f"{int((per_group > 1).sum())} groups straddle folds")


def oof_scores(dev: pd.DataFrame, oof_pred: np.ndarray) -> dict:
    """Selection score (installed-only macro-F1) plus all-image metrics."""
    y = dev["y"].to_numpy()
    inst = (dev["context"] == "installed").to_numpy()
    m_all = basic_metrics(y, oof_pred)
    m_inst = basic_metrics(y[inst], oof_pred[inst])
    return {
        "cv_installed_macro_f1": m_inst["macro_f1"],
        "cv_installed_accuracy": m_inst["accuracy"],
        "cv_macro_f1": m_all["macro_f1"],
        "cv_accuracy": m_all["accuracy"],
        "n_installed": int(inst.sum()),
        "n": int(len(y)),
    }


def fold_summary(dev: pd.DataFrame, folds: np.ndarray) -> pd.DataFrame:
    """Images per fold and class (installed in parentheses is a separate table)."""
    return pd.crosstab(dev["label"], folds)
