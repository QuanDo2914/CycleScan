"""Model 2: linear probe on frozen ImageNet ResNet-18 features.

Same backbone, weights, and eval transform as Model 3 (resize 256, center
crop 224, ImageNet normalization), used only as a fixed feature extractor:
the 512-d pooled penultimate vector. No augmentation, no fine-tuning.
Features are extracted once per image and cached in results/features/.
Classifier: standardized features + multinomial L2 LogisticRegression,
C tuned on val macro-F1. If the config sets `cv_folds` (v2), C is chosen by
grouped k-fold CV over train + val (installed-only out-of-fold macro-F1, see
src/cv.py) and the final probe is fit on all of train + val.

Usage:
    python -m src.linear_probe --config configs/linear_probe.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import backbones
from src.cnn_transfer import BACKBONE, eval_transform, preload, pretrained_backbone, seed_torch
from src.common import RESULTS_DIR, load_config, make_run_dir, set_seeds, write_json
from src.dataset import load_split
from src.metrics import basic_metrics, save_split_eval

FEATURE_DIR = RESULTS_DIR / "features"


@torch.no_grad()
def extract(paths: list[str], model: torch.nn.Module | None = None, batch: int = 32,
            backbone: str = BACKBONE, img_size: int | None = None) -> np.ndarray:
    model = model or pretrained_backbone(backbone)
    model.eval()
    tf = eval_transform(backbone, img_size)
    side = backbones.preload_side(backbone, img_size)
    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([tf(im) for im in preload(paths[i : i + batch], side)])
        out.append(model(x).numpy())
    return np.concatenate(out).astype(np.float32)


def cached_features(split: str, paths: list[str], backbone: str = BACKBONE, img_size: int | None = None) -> np.ndarray:
    """Features for a dev split, cached by backbone, input size and the exact list of image paths."""
    key = hashlib.sha1("\n".join(paths).encode()).hexdigest()[:12]
    tag = backbone if img_size is None else f"{backbone}{img_size}"
    path = FEATURE_DIR / f"{tag}_{split}_{key}.npy"
    if path.exists():
        return np.load(path)
    feats = extract(paths, backbone=backbone, img_size=img_size)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    return feats


class ProbePredictor:
    def __init__(self, run_dir: Path) -> None:
        self.pipe = joblib.load(run_dir / "model.joblib")
        cfg = load_config(run_dir / "config.yaml")
        self.name, self.img_size = cfg.get("backbone", BACKBONE), cfg.get("img_size")
        self.backbone = pretrained_backbone(self.name).eval()

    def predict(self, paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
        probs = self.pipe.predict_proba(extract(paths, self.backbone, backbone=self.name, img_size=self.img_size))
        return probs.argmax(axis=1), probs


def build(C: float, seed: int):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed))


def main_cv(cfg: dict, run_dir: Path) -> None:
    """Grouped k-fold CV over train + val for C; refit on all of it."""
    from src.cv import check_folds, load_dev, make_folds, oof_scores

    seed = cfg["seed"]
    dev = load_dev()
    folds = make_folds(dev, cfg["cv_folds"], seed)
    check_folds(dev, folds)
    y = dev["y"].to_numpy()
    bk, size = cfg.get("backbone", BACKBONE), cfg.get("img_size")
    X = cached_features("dev", list(dev["image_path"]), bk, size)
    print(f"dev pool {X.shape}, {dev['group'].nunique()} groups, {cfg['cv_folds']} folds")
    rows, oofs = [], {}
    for i, C in enumerate(cfg["C"]):
        oof = np.zeros(len(dev), dtype=int)
        for f in range(cfg["cv_folds"]):
            tr, ho = folds != f, folds == f
            oof[ho] = build(C, seed).fit(X[tr], y[tr]).predict(X[ho])
        sc = oof_scores(dev, oof)
        rows.append({"idx": i, "C": C, **sc})
        oofs[i] = oof
        print(f"[{i + 1}/{len(cfg['C'])}] C={C} -> CV installed macro-F1 {sc['cv_installed_macro_f1']:.3f} (all {sc['cv_macro_f1']:.3f})")
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "cv_grid_search.csv", index=False)
    best = table.sort_values(["cv_installed_macro_f1", "cv_macro_f1", "idx"], ascending=[False, False, True]).iloc[0]
    i, C = int(best["idx"]), float(best["C"])
    joblib.dump(build(C, seed).fit(X, y), run_dir / "model.joblib")
    rep = save_split_eval(run_dir, "cv_oof", dev, oofs[i], None, seed)
    pd.DataFrame({"image_path": dev["image_path"], "fold": folds}).to_csv(run_dir / "folds.csv", index=False)
    write_json({"model": "linear_probe", "backbone": bk, "selection": f"{cfg['cv_folds']}-fold grouped CV on train+val, installed macro-F1",
                "best": {"C": C}, "n_configs_tried": len(cfg["C"]), "seed": seed, "n_train": len(dev),
                **{k: best[k] for k in ("cv_installed_macro_f1", "cv_installed_accuracy", "cv_macro_f1", "cv_accuracy")}},
               run_dir / "summary.json")
    print(f"best C={C}: CV installed macro-F1 {best['cv_installed_macro_f1']:.3f}, OOF acc {rep['accuracy']:.3f}. Results in {run_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/linear_probe.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = cfg["seed"]
    set_seeds(seed)
    seed_torch(seed)
    run_dir = make_run_dir(cfg["experiment"])
    shutil.copy(args.config, run_dir / "config.yaml")
    if cfg.get("cv_folds"):
        return main_cv(cfg, run_dir)

    train, val = load_split("train"), load_split("val")
    Xtr = cached_features("train", list(train["image_path"]))
    Xva = cached_features("val", list(val["image_path"]))
    print(f"features: train {Xtr.shape}, val {Xva.shape}")

    rows = []
    for i, C in enumerate(cfg["C"]):
        pipe = build(C, seed).fit(Xtr, train["y"])
        m = basic_metrics(val["y"].to_numpy(), pipe.predict(Xva))
        rows.append({"idx": i, "C": C, "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        print(f"[{i + 1}/{len(cfg['C'])}] C={C} -> val acc {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}")
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "grid_search.csv", index=False)
    best = table.sort_values(["val_macro_f1", "val_accuracy", "idx"], ascending=[False, False, True]).iloc[0]
    C = float(best["C"])
    pipe = build(C, seed).fit(Xtr, train["y"])
    joblib.dump(pipe, run_dir / "model.joblib")
    probs = pipe.predict_proba(Xva)
    rep = save_split_eval(run_dir, "val", val, pipe.predict(Xva), probs, seed)
    write_json({"model": "linear_probe", "backbone": BACKBONE, "best": {"C": C}, "n_configs_tried": len(cfg["C"]),
                "seed": seed, "val_accuracy": rep["accuracy"], "val_macro_f1": rep["macro_f1"]}, run_dir / "summary.json")
    print(f"best C={C}: val acc {rep['accuracy']:.3f}, macro-F1 {rep['macro_f1']:.3f}. Results in {run_dir}")


if __name__ == "__main__":
    main()
