import numpy as np
import pandas as pd

from src.cv import check_folds, make_folds, oof_scores


def dev_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame({
        "y": rng.integers(0, 8, n),
        "group": rng.integers(0, 60, n).astype(str),
        "context": rng.choice(["installed", "isolated"], n),
    })


def test_folds_are_grouped_and_cover_everything() -> None:
    dev = dev_frame()
    folds = make_folds(dev, 5, seed=441)
    assert set(folds) == {0, 1, 2, 3, 4}
    check_folds(dev, folds)


def test_oof_scores_installed_subset() -> None:
    dev = dev_frame()
    pred = dev["y"].to_numpy().copy()
    pred[(dev["context"] == "isolated").to_numpy()] = (pred[(dev["context"] == "isolated").to_numpy()] + 1) % 8
    s = oof_scores(dev, pred)
    assert s["cv_installed_accuracy"] == 1.0
    assert s["cv_accuracy"] < 1.0
