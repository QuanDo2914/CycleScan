"""Model 1: HOG features + SVM, tuned on validation.

Preprocessing: grayscale, center square crop, resize to `image_size`
(default 128x128), HOG (scikit-image), standardize (fit on train), SVC.
Grid over HOG cell size x kernel x C (x gamma for RBF). The config with the
best val macro-F1 (ties: accuracy, then smaller grid index) is refit on train
and saved.

If the config sets `cv_folds` (v2 experiments), selection instead uses grouped
k-fold cross-validation over train + val (src/cv.py): the config with the best
out-of-fold macro-F1 on installed photos is refit on all of train + val.

Usage:
    python -m src.baseline_hog_svm --config configs/hog_svm.yaml
"""

from __future__ import annotations

import argparse
import itertools
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.common import load_config, make_run_dir, set_seeds, write_json
from src.dataset import load_split, open_rgb
from src.metrics import basic_metrics, save_split_eval


def center_square(im):
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def gray_array(image_path: str, size: int) -> np.ndarray:
    im = center_square(open_rgb(image_path)).convert("L").resize((size, size))
    return np.asarray(im, dtype=np.float32) / 255.0


def hog_features(gray: np.ndarray, cell: int, orientations: int, block: int) -> np.ndarray:
    return hog(
        gray,
        orientations=orientations,
        pixels_per_cell=(cell, cell),
        cells_per_block=(block, block),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


class HogSvmPredictor:
    """Loads a saved Model 1 run and predicts from image paths."""

    def __init__(self, run_dir: Path) -> None:
        bundle = joblib.load(run_dir / "model.joblib")
        self.pipe = bundle["pipeline"]
        self.hog_cfg = bundle["hog"]

    def features(self, paths: list[str]) -> np.ndarray:
        c = self.hog_cfg
        return np.stack([hog_features(gray_array(p, c["image_size"]), c["cell"], c["orientations"], c["block"]) for p in paths])

    def predict(self, paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
        X = self.features(paths)
        return self.pipe.predict(X), self.pipe.decision_function(X)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/hog_svm.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = cfg["seed"]
    set_seeds(seed)
    run_dir = make_run_dir(cfg["experiment"])
    shutil.copy(args.config, run_dir / "config.yaml")
    if cfg.get("cv_folds"):
        return main_cv(cfg, run_dir)

    train, val = load_split("train"), load_split("val")
    size, ori, block = cfg["image_size"], cfg["orientations"], cfg["cells_per_block"]
    t0 = time.time()
    gray_tr = [gray_array(p, size) for p in train["image_path"]]
    gray_va = [gray_array(p, size) for p in val["image_path"]]
    print(f"loaded {len(train)} train / {len(val)} val images in {time.time() - t0:.0f}s")

    grid = []
    for cell in cfg["cell_sizes"]:
        for kernel, kc in cfg["kernels"].items():
            gammas = kc.get("gamma_multipliers", [None])
            for C, gm in itertools.product(kc["C"], gammas):
                grid.append({"cell": cell, "kernel": kernel, "C": C, "gamma_multiplier": gm})
    print(f"grid: {len(grid)} configurations")

    rows = []
    feats: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i, g in enumerate(grid):
        if g["cell"] not in feats:
            feats[g["cell"]] = (
                np.stack([hog_features(x, g["cell"], ori, block) for x in gray_tr]),
                np.stack([hog_features(x, g["cell"], ori, block) for x in gray_va]),
            )
        Xtr, Xva = feats[g["cell"]]
        pipe = build_pipeline(g, Xtr.shape[1], seed)
        t = time.time()
        pipe.fit(Xtr, train["y"])
        pred = pipe.predict(Xva)
        m = basic_metrics(val["y"].to_numpy(), pred)
        rows.append({**g, "idx": i, "n_features": Xtr.shape[1], "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"], "fit_s": round(time.time() - t, 1)})
        print(f"[{i + 1}/{len(grid)}] {g} -> val acc {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}")

    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "grid_search.csv", index=False)
    best = table.sort_values(["val_macro_f1", "val_accuracy", "idx"], ascending=[False, False, True]).iloc[0]
    g = {k: best[k] for k in ("cell", "kernel", "C", "gamma_multiplier")}
    g["cell"], g["C"] = int(g["cell"]), float(g["C"])
    g["gamma_multiplier"] = None if pd.isna(g["gamma_multiplier"]) else float(g["gamma_multiplier"])
    Xtr, Xva = feats[g["cell"]]
    pipe = build_pipeline(g, Xtr.shape[1], seed).fit(Xtr, train["y"])
    hog_cfg = {"image_size": size, "cell": g["cell"], "orientations": ori, "block": block}
    joblib.dump({"pipeline": pipe, "hog": hog_cfg}, run_dir / "model.joblib")

    scores = pipe.decision_function(Xva)
    rep = save_split_eval(run_dir, "val", val, pipe.predict(Xva), scores, seed)
    write_json({"model": "hog_svm", "best": g, "hog": hog_cfg, "n_configs_tried": len(grid), "seed": seed,
                "val_accuracy": rep["accuracy"], "val_macro_f1": rep["macro_f1"]}, run_dir / "summary.json")
    print(f"best {g}: val acc {rep['accuracy']:.3f}, macro-F1 {rep['macro_f1']:.3f}. Results in {run_dir}")


def make_grid(cfg: dict) -> list[dict]:
    grid = []
    for cell in cfg["cell_sizes"]:
        for kernel, kc in cfg["kernels"].items():
            for C, gm in itertools.product(kc["C"], kc.get("gamma_multipliers", [None])):
                grid.append({"cell": cell, "kernel": kernel, "C": C, "gamma_multiplier": gm})
    return grid


def main_cv(cfg: dict, run_dir: Path) -> None:
    """Grouped k-fold CV over train + val; refit the best config on all of it."""
    from src.cv import check_folds, load_dev, make_folds, oof_scores

    seed, size, ori, block = cfg["seed"], cfg["image_size"], cfg["orientations"], cfg["cells_per_block"]
    dev = load_dev()
    folds = make_folds(dev, cfg["cv_folds"], seed)
    check_folds(dev, folds)
    y = dev["y"].to_numpy()
    gray = [gray_array(p, size) for p in dev["image_path"]]
    print(f"dev pool {len(dev)} images, {dev['group'].nunique()} groups, {cfg['cv_folds']} folds")

    grid = make_grid(cfg)
    feats: dict[int, np.ndarray] = {}
    rows, oofs = [], {}
    for i, g in enumerate(grid):
        if g["cell"] not in feats:
            feats[g["cell"]] = np.stack([hog_features(x, g["cell"], ori, block) for x in gray])
        X = feats[g["cell"]]
        oof = np.zeros(len(dev), dtype=int)
        for f in range(cfg["cv_folds"]):
            tr, ho = folds != f, folds == f
            oof[ho] = build_pipeline(g, X.shape[1], seed).fit(X[tr], y[tr]).predict(X[ho])
        sc = oof_scores(dev, oof)
        rows.append({**g, "idx": i, **sc})
        oofs[i] = oof
        print(f"[{i + 1}/{len(grid)}] {g} -> CV installed macro-F1 {sc['cv_installed_macro_f1']:.3f} (all {sc['cv_macro_f1']:.3f})")

    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "cv_grid_search.csv", index=False)
    best = table.sort_values(["cv_installed_macro_f1", "cv_macro_f1", "idx"], ascending=[False, False, True]).iloc[0]
    i = int(best["idx"])
    g = dict(grid[i])
    X = feats[g["cell"]]
    pipe = build_pipeline(g, X.shape[1], seed).fit(X, y)
    hog_cfg = {"image_size": size, "cell": g["cell"], "orientations": ori, "block": block}
    joblib.dump({"pipeline": pipe, "hog": hog_cfg}, run_dir / "model.joblib")
    rep = save_split_eval(run_dir, "cv_oof", dev, oofs[i], None, seed)
    pd.DataFrame({"image_path": dev["image_path"], "fold": folds}).to_csv(run_dir / "folds.csv", index=False)
    write_json({"model": "hog_svm", "selection": f"{cfg['cv_folds']}-fold grouped CV on train+val, installed macro-F1",
                "best": g, "hog": hog_cfg, "n_configs_tried": len(grid), "seed": seed, "n_train": len(dev),
                **{k: best[k] for k in ("cv_installed_macro_f1", "cv_installed_accuracy", "cv_macro_f1", "cv_accuracy")}},
               run_dir / "summary.json")
    print(f"best {g}: CV installed macro-F1 {best['cv_installed_macro_f1']:.3f}, OOF acc {rep['accuracy']:.3f}. Results in {run_dir}")


def build_pipeline(g: dict, n_features: int, seed: int):
    if g["kernel"] == "linear":
        svc = SVC(kernel="linear", C=g["C"], class_weight="balanced", random_state=seed)
    else:
        # Features are standardized, so sklearn's gamma="scale" is ~1/n_features.
        gamma = g["gamma_multiplier"] / n_features
        svc = SVC(kernel="rbf", C=g["C"], gamma=gamma, class_weight="balanced", random_state=seed)
    return make_pipeline(StandardScaler(), svc)


if __name__ == "__main__":
    main()
