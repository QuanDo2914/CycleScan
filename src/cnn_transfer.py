"""Model 3: fine-tuned ImageNet ResNet-18, tuned on validation.

Stage A: frozen backbone, train a new linear head (warm start).
Stage B: unfreeze the last `unfreeze_blocks` residual stages and fine-tune
with a lower learning rate. Early stopping and the epoch choice use val
macro-F1 only. Augmentation (random resized crop, flip, color jitter) is
applied to train only.

The grid (learning rate x unfrozen blocks x augmentation on/off) is in the
config; every configuration is trained from the same seed, and the one with
the best val macro-F1 is saved.

If the config sets `cv_folds` (v2 experiments), selection instead uses
grouped k-fold cross-validation over train + val (src/cv.py). Every grid point
is trained on each fold for a fixed schedule (stage A, then stage B with a
cosine schedule over `max_epochs`), and its held-out fold is predicted after
every stage-B epoch. The (configuration, number of stage-B epochs) with the
best out-of-fold macro-F1 on installed photos (3-epoch moving average, to
avoid picking a lucky epoch) is then retrained on all of train + val with the
same schedule, stopped at that epoch. v2 grid options: label smoothing and
class-balanced sampling (instead of a class-weighted loss).

Also provides the backbone and eval transform shared with Model 2.

Usage:
    python -m src.cnn_transfer --config configs/cnn_transfer.yaml
"""

from __future__ import annotations

import argparse
import copy
import itertools
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.common import CLASSES, load_config, make_run_dir, set_seeds, write_json
from src.dataset import class_weights, load_split, open_rgb
from src.metrics import basic_metrics, save_split_eval

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
BACKBONE = "resnet18"


def seed_torch(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(augment: bool, min_scale: float = 0.5) -> transforms.Compose:
    if not augment:
        return eval_transform()
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(min_scale, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def pretrained_backbone() -> nn.Module:
    """ResNet-18 with ImageNet weights; `fc` replaced by Identity (512-d pooled features)."""
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()
    return m


def preload(paths: list[str], short_side: int = 288) -> list:
    """Decode every image once, downscaled (keeps aspect), so epochs are fast."""
    out = []
    for p in paths:
        im = open_rgb(p)
        s = short_side / min(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)))
        out.append(im)
    return out


class ImageDataset(Dataset):
    def __init__(self, images: list, y: np.ndarray, tf) -> None:
        self.images, self.y, self.tf = images, y, tf

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int):
        return self.tf(self.images[i]), int(self.y[i])


class Classifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = pretrained_backbone()
        self.head = nn.Linear(512, len(CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def set_trainable(model: Classifier, unfreeze_blocks: int) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = False
    stages = ["layer4", "layer3", "layer2", "layer1"][:unfreeze_blocks]
    for name in stages:
        for p in getattr(model.backbone, name).parameters():
            p.requires_grad = True


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, dev: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for x, _ in loader:
        probs.append(torch.softmax(model(x.to(dev)), dim=1).cpu().numpy())
    return np.concatenate(probs)


def run_epoch(model, loader, opt, loss_fn, dev) -> float:
    model.train()
    # BatchNorm statistics stay frozen in frozen stages (eval mode there).
    for name, mod in model.backbone.named_children():
        if not any(p.requires_grad for p in mod.parameters()):
            mod.eval()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def train_one(cfg: dict, g: dict, data: dict, dev: torch.device, log: list) -> tuple[Classifier, dict]:
    """Train stage A then B for one grid point; return the best-val model and its history."""
    seed_torch(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    tr_ds = ImageDataset(data["train_images"], data["y_train"], train_transform(g["augment"]))
    tr_loader = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True, generator=gen, num_workers=0)
    va_loader = data["val_loader"]
    weights = torch.tensor(class_weights(data["y_train"]), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    y_val = data["y_val"]

    model = Classifier().to(dev)
    best = {"macro_f1": -1.0, "accuracy": -1.0}
    best_state = None
    history = []

    def evaluate_epoch(stage: str, epoch: int, train_loss: float) -> None:
        nonlocal best, best_state
        pred = predict_loader(model, va_loader, dev).argmax(axis=1)
        m = basic_metrics(y_val, pred)
        history.append({**g, "stage": stage, "epoch": epoch, "train_loss": round(train_loss, 4), "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        if (m["macro_f1"], m["accuracy"]) > (best["macro_f1"], best["accuracy"]):
            best = {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "stage": stage, "epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())

    # Stage A: head only.
    set_trainable(model, 0)
    opt = torch.optim.AdamW(model.head.parameters(), lr=cfg["stage_a"]["lr"], weight_decay=cfg["weight_decay"])
    for ep in range(cfg["stage_a"]["epochs"]):
        evaluate_epoch("A", ep + 1, run_epoch(model, tr_loader, opt, loss_fn, dev))

    # Stage B: last blocks + head, lower lr, early stopping on val macro-F1.
    set_trainable(model, g["unfreeze_blocks"])
    opt = torch.optim.AdamW([
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": g["lr_b"]},
        {"params": model.head.parameters(), "lr": g["lr_b"] * cfg["stage_b"]["head_lr_mult"]},
    ], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["stage_b"]["max_epochs"])
    since_best = 0
    for ep in range(cfg["stage_b"]["max_epochs"]):
        before = best["macro_f1"], best["accuracy"]
        evaluate_epoch("B", ep + 1, run_epoch(model, tr_loader, opt, loss_fn, dev))
        sched.step()
        since_best = 0 if (best["macro_f1"], best["accuracy"]) > before else since_best + 1
        if since_best >= cfg["stage_b"]["patience"]:
            break
    model.load_state_dict(best_state)
    log.extend(history)
    return model, best


class CnnPredictor:
    def __init__(self, run_dir: Path, dev: torch.device | None = None) -> None:
        self.dev = dev or torch.device("cpu")
        self.model = Classifier()
        self.model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
        self.model.to(self.dev).eval()
        self.tf = eval_transform()

    @torch.no_grad()
    def predict(self, paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
        probs = []
        for i in range(0, len(paths), 32):
            # Same decode + downscale as training, so val/test see identical pixels.
            x = torch.stack([self.tf(im) for im in preload(paths[i : i + 32])]).to(self.dev)
            probs.append(torch.softmax(self.model(x), dim=1).cpu().numpy())
        p = np.concatenate(probs)
        return p.argmax(axis=1), p


def fit_fixed(cfg: dict, g: dict, images: list, y: np.ndarray, dev: torch.device, epochs_b: int,
              on_epoch=None) -> Classifier:
    """Stage A then `epochs_b` stage-B epochs (cosine over max_epochs), no early stopping.

    on_epoch(epoch, model) is called after every stage-B epoch (used to score
    the held-out fold in CV). Nothing here looks at held-out data.
    """
    seed_torch(cfg["seed"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    ds = ImageDataset(images, y, train_transform(True, cfg.get("rrc_min_scale", 0.5)))
    if g["sampler"] == "balanced":
        w = class_weights(y)[y]
        sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(y), replacement=True, generator=gen)
        loader = DataLoader(ds, batch_size=cfg["batch_size"], sampler=sampler, num_workers=0)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=g["label_smoothing"])
    else:
        loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, generator=gen, num_workers=0)
        weights = torch.tensor(class_weights(y), dtype=torch.float32, device=dev)
        loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=g["label_smoothing"])

    model = Classifier().to(dev)
    set_trainable(model, 0)
    opt = torch.optim.AdamW(model.head.parameters(), lr=cfg["stage_a"]["lr"], weight_decay=cfg["weight_decay"])
    for _ in range(cfg["stage_a"]["epochs"]):
        run_epoch(model, loader, opt, loss_fn, dev)

    set_trainable(model, g["unfreeze_blocks"])
    opt = torch.optim.AdamW([
        {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": g["lr_b"]},
        {"params": model.head.parameters(), "lr": g["lr_b"] * cfg["stage_b"]["head_lr_mult"]},
    ], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["stage_b"]["max_epochs"])
    for ep in range(epochs_b):
        run_epoch(model, loader, opt, loss_fn, dev)
        sched.step()
        if on_epoch is not None:
            on_epoch(ep + 1, model)
    return model


def main_cv(cfg: dict, run_dir: Path, dev: torch.device) -> None:
    from src.cv import check_folds, load_dev, make_folds, oof_scores

    seed, k, max_b = cfg["seed"], cfg["cv_folds"], cfg["stage_b"]["max_epochs"]
    data = load_dev()
    folds = make_folds(data, k, seed)
    check_folds(data, folds)
    y = data["y"].to_numpy()
    t0 = time.time()
    images = preload(list(data["image_path"]))
    print(f"device {dev}; dev pool {len(data)} images, {data['group'].nunique()} groups, {k} folds, loaded in {time.time() - t0:.0f}s")

    keys = list(cfg["grid"])
    grid = [dict(zip(keys, v)) for v in itertools.product(*(cfg["grid"][kk] for kk in keys))]
    print(f"grid: {len(grid)} configurations x {k} folds")
    rows, oof_by = [], {}
    for i, g in enumerate(grid):
        t = time.time()
        oof = np.zeros((max_b, len(data), len(CLASSES)), dtype=np.float32)
        for f in range(k):
            tr, ho = np.where(folds != f)[0], np.where(folds == f)[0]
            ho_loader = DataLoader(ImageDataset([images[j] for j in ho], y[ho], eval_transform()), batch_size=64)

            def score(ep: int, model: nn.Module) -> None:
                oof[ep - 1, ho] = predict_loader(model, ho_loader, dev)

            fit_fixed(cfg, g, [images[j] for j in tr], y[tr], dev, max_b, score)
        per_epoch = [oof_scores(data, oof[e].argmax(axis=1)) for e in range(max_b)]
        inst = np.array([p["cv_installed_macro_f1"] for p in per_epoch])
        smooth = np.convolve(np.pad(inst, 1, mode="edge"), np.ones(3) / 3, mode="valid")
        for e, p in enumerate(per_epoch):
            rows.append({**g, "idx": i, "epochs_b": e + 1, **p, "cv_installed_macro_f1_smoothed": float(smooth[e])})
        e_best = int(np.argmax(smooth))
        oof_by[i] = oof
        print(f"[{i + 1}/{len(grid)}] {g} -> best CV installed macro-F1 {smooth[e_best]:.3f} (smoothed) at B{e_best + 1}, "
              f"raw {inst[e_best]:.3f}; {(time.time() - t) / 60:.1f} min")
        pd.DataFrame(rows).to_csv(run_dir / "cv_grid_search.csv", index=False)

    table = pd.DataFrame(rows)
    best = table.sort_values(["cv_installed_macro_f1_smoothed", "cv_macro_f1", "idx", "epochs_b"],
                             ascending=[False, False, True, True]).iloc[0]
    i, e = int(best["idx"]), int(best["epochs_b"])
    g = grid[i]
    print(f"selected {g} with {e} stage-B epochs; retraining on all {len(data)} dev images")
    model = fit_fixed(cfg, g, images, y, dev, e)
    torch.save(model.to("cpu").state_dict(), run_dir / "model.pt")
    oof_probs = oof_by[i][e - 1]
    rep = save_split_eval(run_dir, "cv_oof", data, oof_probs.argmax(axis=1), oof_probs, seed)
    pd.DataFrame({"image_path": data["image_path"], "fold": folds}).to_csv(run_dir / "folds.csv", index=False)
    write_json({"model": "cnn_transfer", "backbone": BACKBONE,
                "selection": f"{k}-fold grouped CV on train+val, installed macro-F1 (3-epoch moving average)",
                "best": {**g, "epochs_b": e}, "n_configs_tried": len(grid), "seed": seed, "device": str(dev), "n_train": len(data),
                **{kk: float(best[kk]) for kk in ("cv_installed_macro_f1", "cv_installed_macro_f1_smoothed", "cv_installed_accuracy", "cv_macro_f1", "cv_accuracy")}},
               run_dir / "summary.json")
    print(f"CV OOF acc {rep['accuracy']:.3f}, macro-F1 {rep['macro_f1']:.3f}. Results in {run_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/cnn_transfer.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seeds(cfg["seed"])
    seed_torch(cfg["seed"])
    dev = device()
    run_dir = make_run_dir(cfg["experiment"])
    shutil.copy(args.config, run_dir / "config.yaml")
    if cfg.get("cv_folds"):
        return main_cv(cfg, run_dir, dev)

    train, val = load_split("train"), load_split("val")
    t0 = time.time()
    data = {
        "train_images": preload(list(train["image_path"])),
        "y_train": train["y"].to_numpy(),
        "y_val": val["y"].to_numpy(),
    }
    val_images = preload(list(val["image_path"]))
    data["val_loader"] = DataLoader(ImageDataset(val_images, data["y_val"], eval_transform()), batch_size=64)
    print(f"device {dev}; loaded {len(train)} train / {len(val)} val in {time.time() - t0:.0f}s")

    grid = [dict(zip(("lr_b", "unfreeze_blocks", "augment"), v))
            for v in itertools.product(cfg["grid"]["lr_b"], cfg["grid"]["unfreeze_blocks"], cfg["grid"]["augment"])]
    print(f"grid: {len(grid)} configurations")
    log: list = []
    results = []
    best_model, best_key, best_g = None, None, None
    for i, g in enumerate(grid):
        t = time.time()
        model, best = train_one(cfg, g, data, dev, log)
        results.append({**g, "idx": i, "val_macro_f1": best["macro_f1"], "val_accuracy": best["accuracy"],
                        "best_stage": best["stage"], "best_epoch": best["epoch"], "minutes": round((time.time() - t) / 60, 1)})
        print(f"[{i + 1}/{len(grid)}] {g} -> best val macro-F1 {best['macro_f1']:.3f} acc {best['accuracy']:.3f} at {best['stage']}{best['epoch']}")
        key = (best["macro_f1"], best["accuracy"], -i)
        if best_key is None or key > best_key:
            best_key, best_g = key, g
            best_model = model.to("cpu")
        pd.DataFrame(log).to_csv(run_dir / "training_log.csv", index=False)
        pd.DataFrame(results).to_csv(run_dir / "grid_search.csv", index=False)

    torch.save(best_model.state_dict(), run_dir / "model.pt")
    pred = CnnPredictor(run_dir, dev)
    y_pred, probs = pred.predict(list(val["image_path"]))
    rep = save_split_eval(run_dir, "val", val, y_pred, probs, cfg["seed"])
    best_row = max(results, key=lambda r: (r["val_macro_f1"], r["val_accuracy"], -r["idx"]))
    write_json({"model": "cnn_transfer", "backbone": BACKBONE, "best": best_g, "best_row": best_row,
                "n_configs_tried": len(grid), "seed": cfg["seed"], "device": str(dev),
                "val_accuracy": rep["accuracy"], "val_macro_f1": rep["macro_f1"]}, run_dir / "summary.json")
    print(f"best {best_g}: val acc {rep['accuracy']:.3f}, macro-F1 {rep['macro_f1']:.3f}. Results in {run_dir}")


if __name__ == "__main__":
    main()
