"""Final evaluation on a frozen test split. Shared by all three models.

This is the ONLY code allowed to load a test split. Each (model run, test
split) pair is evaluated exactly once: the pair is recorded in
results/test_registry.json and a second attempt is refused.

For each model: accuracy, macro-F1, per-class P/R/F1, confusion matrix
(counts and row-normalized), part-level bootstrap 95% CIs, CPU inference
time per image (batch size 1, median). Across models: exact McNemar tests on
paired predictions for every pair, Holm-corrected. Misclassified images are
linked into misclassified/<true>__<pred>/ for error analysis.

Usage:
    python -m src.evaluate --config configs/evaluate.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.common import CLASSES, RESULTS_DIR, ROOT, load_config, make_run_dir, set_seeds, write_json
from src.dataset import TEST_SPLITS, load_split
from src.metrics import holm, mcnemar_exact, save_split_eval

REGISTRY = RESULTS_DIR / "test_registry.json"


def load_predictor(model: str, run_dir: Path):
    if model == "hog_svm":
        from src.baseline_hog_svm import HogSvmPredictor

        return HogSvmPredictor(run_dir)
    if model == "linear_probe":
        from src.linear_probe import ProbePredictor

        return ProbePredictor(run_dir)
    if model == "cnn_transfer":
        from src.cnn_transfer import CnnPredictor

        return CnnPredictor(run_dir, torch.device("cpu"))
    raise ValueError(model)


def time_per_image(predictor, paths: list[str], n: int, warmup: int = 3) -> dict:
    """CPU, batch size 1: median seconds per image over n single-image calls (load + predict)."""
    torch.set_num_threads(1)
    sample = paths[: max(1, min(n, len(paths)))]
    for p in sample[:warmup]:
        predictor.predict([p])
    times = []
    for p in sample:
        t = time.perf_counter()
        predictor.predict([p])
        times.append(time.perf_counter() - t)
    torch.set_num_threads(os.cpu_count() or 1)
    return {"median_ms": round(1000 * float(np.median(times)), 2), "n_images": len(times), "threads": 1, "device": "cpu", "batch_size": 1}


def check_registry(runs: dict[str, str], split: str) -> dict:
    reg = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {"evaluations": []}
    done = {(e["run_dir"], e["split"]) for e in reg["evaluations"]}
    repeat = [r for r in runs.values() if (r, split) in done]
    if repeat:
        raise SystemExit(f"already evaluated on {split}: {repeat}. The test set is used once per model.")
    return reg


def link_misclassified(pred_csv: Path, out_dir: Path) -> int:
    df = pd.read_csv(pred_csv)
    wrong = df[~df["correct"]]
    for r in wrong.itertuples():
        d = out_dir / f"{r.label}__{r.pred}"
        d.mkdir(parents=True, exist_ok=True)
        src = ROOT / r.image_path
        os.symlink(os.path.relpath(src, d), d / src.name)
    return len(wrong)


def plot_confusions(out_dir: Path, metrics: dict[str, dict]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping figures (numbers are in the JSON files)")
        return
    for model, m in metrics.items():
        for key, fmt in (("confusion_matrix", "d"), ("confusion_matrix_row_normalized", ".2f")):
            cm = np.array(m[key])
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
            ax.set_yticks(range(len(CLASSES)), CLASSES)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            thresh = cm.max() / 2
            for i, j in itertools.product(range(len(CLASSES)), repeat=2):
                ax.text(j, i, format(cm[i, j], fmt), ha="center", va="center", fontsize=8, color="white" if cm[i, j] > thresh else "black")
            ax.set_title(f"{model}: {key.replace('_', ' ')}")
            fig.tight_layout()
            fig.savefig(out_dir / f"{model}_{key}.png", dpi=150)
            plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/evaluate.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    split: str = cfg["split"]
    if split not in TEST_SPLITS:
        raise SystemExit(f"evaluate.py is for test splits only ({sorted(TEST_SPLITS)})")
    runs: dict[str, str] = cfg["runs"]
    seed = cfg["seed"]
    set_seeds(seed)
    reg = check_registry(runs, split)

    test = load_split(split, allow_test=True)
    paths = list(test["image_path"])
    run_dir = make_run_dir(f"evaluate_{split}")
    shutil.copy(args.config, run_dir / "config.yaml")
    print(f"{split}: {len(test)} images, {test['part_id'].nunique()} parts")

    # Record the evaluation before predicting, so a crash cannot be retried silently.
    for model, r in runs.items():
        reg["evaluations"].append({"model": model, "run_dir": r, "split": split, "eval_dir": os.path.relpath(run_dir, ROOT)})
    write_json(reg, REGISTRY)

    preds: dict[str, np.ndarray] = {}
    metrics: dict[str, dict] = {}
    summary: dict = {"split": split, "n_images": len(test), "n_parts": int(test["part_id"].nunique()), "seed": seed, "models": {}}
    for model, r in runs.items():
        predictor = load_predictor(model, ROOT / r)
        y_pred, scores = predictor.predict(paths)
        preds[model] = y_pred
        rep = save_split_eval(run_dir, model, test, y_pred, scores, seed)
        rep["inference_time"] = time_per_image(predictor, paths, cfg["timing_images"])
        write_json(rep, run_dir / f"{model}_metrics.json")
        metrics[model] = rep
        n_wrong = link_misclassified(run_dir / f"{model}_predictions.csv", run_dir / "misclassified" / model)
        summary["models"][model] = {
            "run_dir": r,
            "accuracy": rep["accuracy"],
            "accuracy_ci95": rep["bootstrap"]["accuracy_ci95"],
            "macro_f1": rep["macro_f1"],
            "macro_f1_ci95": rep["bootstrap"]["macro_f1_ci95"],
            "median_ms_per_image_cpu": rep["inference_time"]["median_ms"],
            "n_misclassified": n_wrong,
        }
        print(f"{model}: acc {rep['accuracy']:.3f} {rep['bootstrap']['accuracy_ci95']}, macro-F1 {rep['macro_f1']:.3f}, "
              f"{rep['inference_time']['median_ms']} ms/img")

    y_true = test["y"].to_numpy()
    tests = {f"{a}_vs_{b}": mcnemar_exact(y_true, preds[a], preds[b]) for a, b in itertools.combinations(runs, 2)}
    corrected = holm({k: v["p_value"] for k, v in tests.items()}, alpha=cfg["alpha"])
    for k in tests:
        tests[k].update(corrected[k])
        print(f"McNemar {k}: {tests[k]}")
    summary["mcnemar_holm"] = tests
    write_json(summary, run_dir / "summary.json")
    plot_confusions(run_dir, metrics)
    print(f"results in {os.path.relpath(run_dir, ROOT)}")


if __name__ == "__main__":
    main()
