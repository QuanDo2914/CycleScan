"""Selective prediction: answer only when the top class probability is high enough.

The threshold is chosen on out-of-fold CV predictions (installed photos) as the lowest
value whose accuracy on the answered images reaches `target_accuracy`. It is then applied,
unchanged, to saved test predictions. Nothing is retrained and no test data picks the threshold.

Usage:
    python -m src.selective --config configs/selective.yaml
"""

from __future__ import annotations

import argparse
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import CLASSES, ROOT, load_config, make_run_dir, write_json  # noqa: E402

SCORE_COLS = [f"score_{c}" for c in CLASSES]


def conf_correct(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return df[SCORE_COLS].max(axis=1).to_numpy(), (df["label"] == df["pred"]).to_numpy()


def at_threshold(conf: np.ndarray, ok: np.ndarray, t: float) -> dict:
    keep = conf >= t
    return {"threshold": round(float(t), 4), "coverage": float(keep.mean()),
            "accuracy_answered": float(ok[keep].mean()) if keep.any() else float("nan"),
            "n_answered": int(keep.sum()), "n": int(len(ok)), "accuracy_all": float(ok.mean())}


def curve(conf: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-conf)
    hits = np.cumsum(ok[order])
    n = np.arange(1, len(ok) + 1)
    return n / len(ok), hits / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/selective.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)

    cv = pd.read_csv(ROOT / cfg["cv_run"] / "cv_oof_predictions.csv")
    if cfg.get("subset") == "installed":
        cv = cv[cv["context"] == "installed"]
    conf, ok = conf_correct(cv)

    candidates = np.unique(conf)
    good = [t for t in candidates if ok[conf >= t].mean() >= cfg["target_accuracy"]]
    chosen = float(min(good))
    out = {"target_accuracy": cfg["target_accuracy"], "chosen_on": "cv_oof_installed",
           "cv": {"chosen": at_threshold(conf, ok, chosen),
                  "app": [at_threshold(conf, ok, t) for t in cfg["app_thresholds"]]},
           "test": {}}

    fig, ax = plt.subplots(figsize=(6, 4))
    cov, acc = curve(conf, ok)
    ax.plot(cov, acc, color="#2a6fdb", label=f"CV, installed (n={len(ok)})")
    for name, path in cfg["test_runs"].items():
        te = pd.read_csv(ROOT / path)
        tc, tk = conf_correct(te)
        out["test"][name] = {"chosen": at_threshold(tc, tk, chosen),
                             "app": [at_threshold(tc, tk, t) for t in cfg["app_thresholds"]]}
        c2, a2 = curve(tc, tk)
        ax.plot(c2, a2, color="#e07b1a", label=f"{name} (n={len(tk)})")
        r = out["test"][name]["chosen"]
        ax.scatter([r["coverage"]], [r["accuracy_answered"]], color="#e07b1a", zorder=3)
    r = out["cv"]["chosen"]
    ax.scatter([r["coverage"]], [r["accuracy_answered"]], color="#2a6fdb", zorder=3,
               label=f"threshold {chosen:.2f} (chosen on CV)")
    ax.set_xlabel("Coverage (share of photos answered)")
    ax.set_ylabel("Accuracy on answered photos")
    ax.set_ylim(0.85, 1.005)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Fine-tuned ConvNeXt-T: answer only when confident")
    fig.tight_layout()

    run_dir = make_run_dir("selective")
    shutil.copy(ROOT / args.config, run_dir / "config.yaml")
    write_json(out, run_dir / "summary.json")
    fig.savefig(run_dir / "selective_prediction.png", dpi=160)
    fig.savefig(ROOT / "report" / "figures" / "selective_prediction.png", dpi=160)
    print(f"-> {run_dir.relative_to(ROOT)}")
    print(f"chosen threshold {chosen:.3f}: CV {out['cv']['chosen']}")
    for name, v in out["test"].items():
        print(f"{name}: {v['chosen']}")
        for a in v["app"]:
            print(f"  app {a}")
    for a in out["cv"]["app"]:
        print(f"  cv app {a}")


if __name__ == "__main__":
    main()
