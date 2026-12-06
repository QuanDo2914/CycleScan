"""Metrics shared by validation reporting and the final test evaluation.

Every number for every model is computed by these functions, so the three
models are always measured the same way.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import binom
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.common import CLASSES

K = len(CLASSES)


def basic_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(K))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(CLASSES)
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_normalized": np.round(cm_norm, 4).tolist(),
    }


def bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 441
) -> dict:
    """95% percentile CIs for accuracy and macro-F1, resampling whole groups (part_id)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_of = {g: np.nonzero(groups == g)[0] for g in uniq}
    accs, f1s = [], []
    labels = list(range(K))
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_of[g] for g in pick])
        accs.append(accuracy_score(y_true[idx], y_pred[idx]))
        f1s.append(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return {"accuracy_ci95": q(accs), "macro_f1_ci95": q(f1s), "n_boot": n_boot, "n_groups": int(len(uniq)), "seed": seed}


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact (binomial) two-sided McNemar test on paired predictions."""
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    n01 = int((a_ok & ~b_ok).sum())  # A right, B wrong
    n10 = int((~a_ok & b_ok).sum())  # A wrong, B right
    n = n01 + n10
    p = 1.0 if n == 0 else float(min(1.0, 2 * binom.cdf(min(n01, n10), n, 0.5)))
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": p}


def holm(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni step-down correction. Returns adjusted p and reject flag."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        out[name] = {"p_raw": p, "p_holm": adj, "significant": adj < alpha}
    return out


def full_report(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray, installed: np.ndarray, seed: int) -> dict:
    """Basic metrics + part-level bootstrap CIs, plus the installed-only subset."""
    rep = basic_metrics(y_true, y_pred)
    rep["bootstrap"] = bootstrap_ci(y_true, y_pred, groups, seed=seed)
    if installed.any() and not installed.all():
        sub = basic_metrics(y_true[installed], y_pred[installed])
        rep["installed_only"] = {k: sub[k] for k in ("n", "accuracy", "macro_f1")}
    return rep


def save_split_eval(run_dir, name: str, df, y_pred: np.ndarray, scores: np.ndarray | None, seed: int) -> dict:
    """Write <name>_predictions.csv and <name>_metrics.json for one split; return the metrics."""
    import pandas as pd

    from src.common import write_json

    y_true = df["y"].to_numpy()
    rep = full_report(y_true, y_pred, df["part_id"].to_numpy(), (df["context"] == "installed").to_numpy(), seed)
    out = df[["image_path", "label", "part_id", "context"]].copy()
    out["pred"] = [CLASSES[i] for i in y_pred]
    out["correct"] = out["pred"] == out["label"]
    if scores is not None:
        for i, c in enumerate(CLASSES):
            out[f"score_{c}"] = np.round(scores[:, i], 5)
    out.to_csv(run_dir / f"{name}_predictions.csv", index=False)
    write_json(rep, run_dir / f"{name}_metrics.json")
    return rep
