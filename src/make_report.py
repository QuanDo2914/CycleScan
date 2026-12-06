"""Build report tables and figures from saved result files only (no test images opened).

Reads the split run, the three training runs and the evaluation run, and writes
Markdown tables plus figures into report/. Every number comes from results/.

Usage:
    python -m src.make_report --eval-dir results/<timestamp>_evaluate_test
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from src.common import CLASSES, RESULTS_DIR, ROOT

MODELS = {"hog_svm": "HOG + SVM", "linear_probe": "Linear probe (frozen ResNet-18)", "cnn_transfer": "Fine-tuned ResNet-18"}


def ci(x: list[float]) -> str:
    return f"[{x[0]:.3f}, {x[1]:.3f}]"


def main_table(summary: dict) -> str:
    rows = ["| Model | Accuracy | 95% CI | Macro-F1 | 95% CI | CPU ms/img |", "|---|---|---|---|---|---|"]
    for m, name in MODELS.items():
        s = summary["models"][m]
        rows.append(f"| {name} | {s['accuracy']:.3f} | {ci(s['accuracy_ci95'])} | {s['macro_f1']:.3f} | "
                    f"{ci(s['macro_f1_ci95'])} | {s['median_ms_per_image_cpu']} |")
    return "\n".join(rows)


def mcnemar_table(summary: dict) -> str:
    rows = ["| Pair (A vs B) | A right, B wrong | A wrong, B right | p (exact) | p (Holm) | Significant at 0.05 |",
            "|---|---|---|---|---|---|"]
    for k, t in summary["mcnemar_holm"].items():
        rows.append(f"| {k.replace('_vs_', ' vs ')} | {t['a_right_b_wrong']} | {t['a_wrong_b_right']} | "
                    f"{t['p_raw']:.3g} | {t['p_holm']:.3g} | {'yes' if t['significant'] else 'no'} |")
    return "\n".join(rows)


def per_class_table(eval_dir: Path) -> str:
    rows = ["| Class | " + " | ".join(f"{MODELS[m]} F1" for m in MODELS) + " | Support |", "|---|" + "---|" * (len(MODELS) + 1)]
    reps = {m: json.loads((eval_dir / f"{m}_metrics.json").read_text())["per_class"] for m in MODELS}
    for c in CLASSES:
        f1s = " | ".join(f"{reps[m][c]['f1']:.3f}" for m in MODELS)
        rows.append(f"| {c} | {f1s} | {reps['cnn_transfer'][c]['support']} |")
    return "\n".join(rows)


def val_table(runs: dict[str, str]) -> str:
    rows = ["| Model | Selected configuration | Val accuracy | Val macro-F1 | Val macro-F1 (installed only) | Configs tried |",
            "|---|---|---|---|---|---|"]
    for m, r in runs.items():
        s = json.loads((ROOT / r / "summary.json").read_text())
        v = json.loads((ROOT / r / "val_metrics.json").read_text())
        rows.append(f"| {MODELS[m]} | `{json.dumps(s['best'])}` | {v['accuracy']:.3f} | {v['macro_f1']:.3f} | "
                    f"{v['installed_only']['macro_f1']:.3f} (n={v['installed_only']['n']}) | {s['n_configs_tried']} |")
    return "\n".join(rows)


def data_table() -> str:
    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    df = df[df["split"].isin(["train", "val", "test"])]
    t = df.groupby(["label", "split"]).size().unstack(fill_value=0).reindex(CLASSES)[["train", "val", "test"]]
    inst = df[df["context"] == "installed"].groupby(["label", "split"]).size().unstack(fill_value=0).reindex(CLASSES)
    groups = df.groupby(["label", "split"])["bike_id"].nunique().unstack(fill_value=0).reindex(CLASSES)
    rows = ["| Class | Train (installed %) | Val (installed) | Test images | Test photographers |", "|---|---|---|---|---|"]
    for c in CLASSES:
        rows.append(f"| {c} | {t.loc[c, 'train']} ({100 * inst.loc[c, 'train'] / t.loc[c, 'train']:.0f}%) | "
                    f"{t.loc[c, 'val']} ({inst.loc[c, 'val']}) | {t.loc[c, 'test']} | {groups.loc[c, 'test']} |")
    rows.append(f"| **total** | {t['train'].sum()} | {t['val'].sum()} | {t['test'].sum()} | {df[df.split == 'test'].bike_id.nunique()} |")
    return "\n".join(rows)


# Categorical slots 1-3 of the reference chart palette (validated for CVD separation).
COLORS = {"hog_svm": "#257de0", "linear_probe": "#f47230", "cnn_transfer": "#00b894"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
    return plt


def figure_test_summary(summary: dict, out: Path) -> None:
    """Accuracy and macro-F1 with part-level bootstrap 95% CIs, one bar per model."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    metrics = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]
    w = 0.26
    for i, (m, name) in enumerate(MODELS.items()):
        s = summary["models"][m]
        for j, (k, _) in enumerate(metrics):
            v, (lo, hi) = s[k], s[f"{k}_ci95"]
            x = j + (i - 1) * (w + 0.02)
            ax.bar(x, v, w, color=COLORS[m], label=name if j == 0 else None, edgecolor="white", linewidth=2)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color="#191919", capsize=3, linewidth=1)
            ax.text(x, hi + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color="#191919")
    ax.set_xticks(range(len(metrics)), [n for _, n in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score on web test set (n = %d)" % summary["n_images"])
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=9)
    ax.set_title("Test results with 95% bootstrap CIs (resampled by photographer)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def figure_per_class(eval_dir: Path, out: Path) -> None:
    plt = _plt()
    reps = {m: json.loads((eval_dir / f"{m}_metrics.json").read_text())["per_class"] for m in MODELS}
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.26
    for i, (m, name) in enumerate(MODELS.items()):
        xs = [c + (i - 1) * (w + 0.02) for c in range(len(CLASSES))]
        ax.bar(xs, [reps[m][c]["f1"] for c in CLASSES], w, color=COLORS[m], label=name, edgecolor="white", linewidth=2)
    ax.set_xticks(range(len(CLASSES)), [c.replace("_", " ") for c in CLASSES], rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 on web test set")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def v2_section() -> str:
    """Cross-validated v2 runs (latest of each), if they exist. Never touches a test split."""
    runs = {m: sorted(RESULTS_DIR.glob(f"*_{m}_v2"))[-1:] for m in MODELS}
    if not all(runs.values()):
        return ""
    rows = ["| Model | Selected configuration | CV macro-F1, installed | CV accuracy, installed | CV macro-F1, all | Configs tried |",
            "|---|---|---|---|---|---|"]
    per = {}
    for m, (r,) in runs.items():
        s = json.loads((r / "summary.json").read_text())
        per[m] = json.loads((r / "cv_oof_metrics.json").read_text())["per_class"]
        rows.append(f"| {MODELS[m]} | `{json.dumps(s['best'])}` | {s['cv_installed_macro_f1']:.3f} | {s['cv_installed_accuracy']:.3f} | "
                    f"{s['cv_macro_f1']:.3f} | {s['n_configs_tried']} |")
    pc = ["| Class | " + " | ".join(f"{MODELS[m]} F1" for m in MODELS) + " | Images |", "|---|" + "---|" * (len(MODELS) + 1)]
    for c in CLASSES:
        pc.append(f"| {c} | " + " | ".join(f"{per[m][c]['f1']:.3f}" for m in MODELS) + f" | {per['cnn_transfer'][c]['support']} |")
    text = f"""## v2: more data and 5-fold grouped cross-validation (selected without the test set)

Development pool = train + val ({json.loads((runs['cnn_transfer'][0] / 'summary.json').read_text())['n_train']} images). Scores are out-of-fold
predictions (every image predicted by a model that never saw its photographer group); the selection
score is macro-F1 on installed photos. Run folders: {', '.join(f'`{r[0].relative_to(ROOT)}`' for r in runs.values())}.

{chr(10).join(rows)}

Out-of-fold per-class F1 (all dev images):

{chr(10).join(pc)}
"""
    abl = sorted(RESULTS_DIR.glob("*_cnn_transfer_v2_ablation_weighted_loss"))
    if abl and (abl[-1] / "summary.json").exists():
        a = json.loads((abl[-1] / "summary.json").read_text())
        b = json.loads((runs["cnn_transfer"][0] / "summary.json").read_text())
        text += f"""
Ablation (same CV, same epochs search): class-balanced sampling vs class-weighted loss, layer4 unfrozen, no label smoothing.

| Variant | Best configuration | CV macro-F1, installed (3-epoch avg) |
|---|---|---|
| Balanced sampling (v2) | `{json.dumps(b['best'])}` | {b['cv_installed_macro_f1_smoothed']:.3f} |
| Class-weighted loss (v1 style) | `{json.dumps(a['best'])}` | {a['cv_installed_macro_f1_smoothed']:.3f} |

Both runs use the identical folds (`folds.csv`), so they are points in one CV comparison.
The selection rule (highest smoothed installed CV macro-F1) picks
**{"class-weighted loss" if a['cv_installed_macro_f1_smoothed'] > b['cv_installed_macro_f1_smoothed'] else "balanced sampling"}**
as the final v2 CNN (`{abl[-1].name if a['cv_installed_macro_f1_smoothed'] > b['cv_installed_macro_f1_smoothed'] else runs["cnn_transfer"][0].name}`).
"""
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    args = ap.parse_args()
    eval_dir = ROOT / args.eval_dir
    summary = json.loads((eval_dir / "summary.json").read_text())
    runs = {m: summary["models"][m]["run_dir"] for m in MODELS}
    out = ROOT / "report"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for f in eval_dir.glob("*_confusion_matrix*.png"):
        shutil.copy(f, out / "figures" / f.name)
    figure_test_summary(summary, out / "figures" / "test_accuracy_macro_f1.png")
    figure_per_class(eval_dir, out / "figures" / "test_per_class_f1.png")
    ea = json.loads((eval_dir / "error_analysis" / "error_analysis.json").read_text())
    conf = "\n".join(f"- {MODELS[m]}: " + ", ".join(f"{c['true']} as {c['pred']} ({c['count']})" for c in ea[m]["top_confusions"][:5])
                     for m in MODELS)
    text = f"""# CycleScan results tables

Generated by `src/make_report.py` from `{args.eval_dir}` and the run folders it names. Do not edit numbers by hand.

## Data (grouped splits, seed 441)

{data_table()}

## Model selection on validation

{val_table(runs)}

## Test set ({summary['n_images']} images, {summary['n_parts']} photographer groups), evaluated once

{main_table(summary)}

95% CIs: bootstrap over photographer groups (`part_id`). Inference: CPU, batch size 1, one thread, median.

## Paired comparison: exact McNemar, Holm-corrected over three tests

{mcnemar_table(summary)}

## Per-class F1 on test

{per_class_table(eval_dir)}

## Most frequent test confusions (true as predicted)

{conf}

Images wrong for all three models: {ea['wrong_for_all_models']} ({ea['wrong_for_all_models_by_class']}).

{v2_section()}"""
    (out / "results_tables.md").write_text(text)
    print(f"wrote {out.relative_to(ROOT)}/results_tables.md and figures/")


if __name__ == "__main__":
    main()
