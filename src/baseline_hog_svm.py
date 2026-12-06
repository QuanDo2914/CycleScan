"""Model 1: HOG features + SVM, tuned on validation.

Preprocessing: grayscale, center square crop, resize to `image_size`
(default 128x128), HOG (scikit-image), standardize (fit on train), SVC.
Grid over HOG cell size x kernel x C (x gamma for RBF). The config with the
best val macro-F1 (ties: accuracy, then smaller grid index) is refit on train
and saved.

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
