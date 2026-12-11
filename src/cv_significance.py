"""Paired significance tests on saved cross-validation (out-of-fold) predictions.

Uses only the `cv_oof_predictions.csv` files of finished runs: no images are opened,
nothing is retrained, and no test set is touched. Every run used the same 893
development images and the same 5 grouped folds, so predictions are paired by image.

Note: the selected configuration of each run was chosen on these same folds, so these
p-values are somewhat optimistic; they complement, not replace, a held-out test.

Usage:
    python -m src.cv_significance --config configs/cv_significance.yaml
"""

from __future__ import annotations

import argparse
import shutil

import numpy as np
import pandas as pd

from src.common import CLASSES, ROOT, load_config, make_run_dir, write_json
from src.metrics import basic_metrics, bootstrap_ci, holm, mcnemar_exact


def load_oof(run_dir: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / run_dir / "cv_oof_predictions.csv")
    return df[["image_path", "label", "part_id", "context", "pred"]].set_index("image_path").sort_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cv_significance.yaml")
    cfg = load_config(ap.parse_args().config)

    oof = {name: load_oof(path) for name, path in cfg["runs"].items()}
    ref = next(iter(oof.values()))
    for name, df in oof.items():
        if not df.index.equals(ref.index) or not (df["label"] == ref["label"]).all():
            raise SystemExit(f"{name}: OOF predictions are not paired with the others")

    keep = ref["context"] == "installed" if cfg.get("subset") == "installed" else pd.Series(True, index=ref.index)
    idx = {c: i for i, c in enumerate(CLASSES)}
    y = ref.loc[keep, "label"].map(idx).to_numpy()
    groups = ref.loc[keep, "part_id"].to_numpy()
    preds = {n: df.loc[keep, "pred"].map(idx).to_numpy() for n, df in oof.items()}

    models = {}
    for n, p in preds.items():
        m = basic_metrics(y, p)
        m["bootstrap"] = bootstrap_ci(y, p, groups, n_boot=cfg["n_boot"], seed=cfg["seed"])
        models[n] = {k: m[k] for k in ("n", "accuracy", "macro_f1", "bootstrap")}

    tests = {f"{a}_vs_{b}": mcnemar_exact(y, preds[a], preds[b]) for a, b in cfg["pairs"]}
    adj = holm({k: t["p_value"] for k, t in tests.items()}, alpha=cfg["alpha"])
    for k in tests:
        tests[k].update(adj[k])

    run_dir = make_run_dir("cv_significance")
    shutil.copy(ROOT / ap.parse_args().config, run_dir / "config.yaml")
    write_json({"subset": cfg.get("subset"), "n_images": int(keep.sum()), "n_groups": int(len(np.unique(groups))),
                "models": models, "mcnemar_holm": tests}, run_dir / "summary.json")

    print(f"{int(keep.sum())} images, {len(np.unique(groups))} groups -> {run_dir.relative_to(ROOT)}")
    for n, m in models.items():
        b = m["bootstrap"]
        print(f"{n:32s} acc {m['accuracy']:.3f} {np.round(b['accuracy_ci95'], 3)}  "
              f"F1 {m['macro_f1']:.3f} {np.round(b['macro_f1_ci95'], 3)}")
    for k, t in tests.items():
        print(f"{k:70s} {t['a_right_b_wrong']:4d} {t['a_wrong_b_right']:4d}  p={t['p_raw']:.3g}  holm={t['p_holm']:.3g}  "
              f"{'SIG' if t['significant'] else 'ns'}")


if __name__ == "__main__":
    main()
