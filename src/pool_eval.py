"""Pool two one-time evaluations (e.g. test_own + test_own2) from their SAVED predictions.

Nothing is re-run and no image is opened: the per-image predictions written by
src/evaluate.py are concatenated, and the same metrics, part-level bootstrap CIs and
McNemar/Holm tests are computed on the union.

Usage:
    python -m src.pool_eval --eval-dirs results/<ts>_evaluate_test_own results/<ts>_evaluate_test_own2
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.common import CLASSES, ROOT, make_run_dir, write_json
from src.metrics import basic_metrics, bootstrap_ci, holm, mcnemar_exact

MODELS = ["hog_svm", "linear_probe", "cnn_transfer"]
PAIRS = [("hog_svm", "linear_probe"), ("linear_probe", "cnn_transfer"), ("hog_svm", "cnn_transfer")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dirs", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=441)
    args = ap.parse_args()

    idx = {c: i for i, c in enumerate(CLASSES)}
    preds = {}
    for m in MODELS:
        df = pd.concat([pd.read_csv(ROOT / d / f"{m}_predictions.csv") for d in args.eval_dirs], ignore_index=True)
        preds[m] = df.sort_values("image_path").reset_index(drop=True)
    ref = preds["cnn_transfer"]
    if ref["image_path"].duplicated().any():
        raise SystemExit("an image appears in more than one evaluation")
    y = ref["label"].map(idx).to_numpy()
    groups = ref["part_id"].to_numpy()
    p = {m: preds[m]["pred"].map(idx).to_numpy() for m in MODELS}

    models = {}
    for m in MODELS:
        r = basic_metrics(y, p[m])
        r["bootstrap"] = bootstrap_ci(y, p[m], groups, seed=args.seed)
        models[m] = r
    tests = {f"{a}_vs_{b}": mcnemar_exact(y, p[a], p[b]) for a, b in PAIRS}
    adj = holm({k: t["p_value"] for k, t in tests.items()})
    for k in tests:
        tests[k].update(adj[k])

    run_dir = make_run_dir("pooled_own")
    write_json({"eval_dirs": args.eval_dirs, "n_images": int(len(y)), "n_parts": int(len(np.unique(groups))),
                "models": models, "mcnemar_holm": tests}, run_dir / "summary.json")
    print(f"{len(y)} images, {len(np.unique(groups))} parts -> {run_dir.relative_to(ROOT)}")
    for m in MODELS:
        b = models[m]["bootstrap"]
        print(f"{m}: acc {models[m]['accuracy']:.3f} {np.round(b['accuracy_ci95'], 3)} "
              f"F1 {models[m]['macro_f1']:.3f} {np.round(b['macro_f1_ci95'], 3)}")
    for k, t in tests.items():
        print(f"{k}: {t['a_right_b_wrong']}/{t['a_wrong_b_right']} p_holm={t['p_holm']:.3g}")


if __name__ == "__main__":
    main()
