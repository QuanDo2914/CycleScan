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


BACKBONE_NAMES = {"resnet18": "ResNet-18", "resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-T",
                  "efficientnet_v2_s": "EfficientNetV2-S", "vit_b_16": "ViT-B/16 (SWAG)"}


def _summary(run: Path) -> dict:
    return json.loads((run / "summary.json").read_text())


def v3_candidates() -> tuple[list[dict], list[dict]]:
    """Probe runs (v3 step 1) and every fine-tuned CV run on the shared folds (v2 + v3)."""
    probes, cnns = [], []
    for r in sorted(RESULTS_DIR.glob("*_linear_probe_v3_*")):
        if (r / "summary.json").exists():
            probes.append({"run": r, **_summary(r)})
    for pat in ("*_cnn_transfer_v2", "*_cnn_transfer_v2_ablation_*", "*_cnn_transfer_v3_*"):
        for r in sorted(RESULTS_DIR.glob(pat)):
            if (r / "summary.json").exists():
                s = _summary(r)
                cnns.append({"run": r, "crop": s.get("crop", 224), **s})
    return probes, cnns


def select_v3(probes: list[dict], cnns: list[dict]) -> tuple[dict, dict]:
    """The rule in report/v3_plan.md: best smoothed installed CV macro-F1 among fine-tuned runs
    (ties: no TTA first); Model 2 = the probe on the same backbone."""
    best = max(cnns, key=lambda c: (round(c["cv_installed_macro_f1_smoothed"], 6), not c["best"].get("tta", False)))
    probe = next(p for p in probes if p["backbone"] == best["backbone"])
    return best, probe


def figure_v3(probes: list[dict], cnns: list[dict], out: Path) -> None:
    """CV installed macro-F1 of every probe and fine-tuned candidate (dot plot)."""
    plt = _plt()
    rows = [(f"Probe: {BACKBONE_NAMES[p['backbone']]}", p["cv_installed_macro_f1"], "linear_probe") for p in probes]
    def label(c: dict) -> str:
        n = c["run"].name
        tag = " (v2, weighted loss)" if "v2_ablation" in n else " (v2, balanced sampling)" if n.endswith("cnn_transfer_v2") else ""
        return f"Fine-tuned: {BACKBONE_NAMES[c['backbone']]}" + (f" {c['crop']}px" if c["crop"] != 224 else "") + tag

    rows += [(label(c), c["cv_installed_macro_f1_smoothed"], "cnn_transfer") for c in cnns]
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(rows) + 1.3))
    for kind, name in (("linear_probe", "Frozen features + logistic regression"), ("cnn_transfer", "Fine-tuned")):
        pts = [(i, r[1]) for i, r in enumerate(rows) if r[2] == kind]
        ax.scatter([v for _, v in pts], [i for i, _ in pts], s=60, color=COLORS[kind], label=name, zorder=3,
                   edgecolor="white", linewidth=1.5)
    for i, r in enumerate(rows):
        ax.text(r[1] + 0.005, i, f"{r[1]:.3f}", va="center", fontsize=8, color="#191919")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.set_xlim(0.74, 0.92)
    ax.set_xlabel("CV macro-F1 on installed photos (5 grouped folds, no test data)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def v3_section(out: Path) -> str:
    probes, cnns = v3_candidates()
    if not probes or not any("_v3_" in c["run"].name for c in cnns):
        return ""
    best, probe = select_v3(probes, cnns)
    figure_v3(probes, cnns, out / "figures" / "v3_cv_candidates.png")
    pr = ["| Backbone | Best C | CV macro-F1, installed | CV accuracy, installed | Run |", "|---|---|---|---|---|"]
    for p in probes:
        pr.append(f"| {BACKBONE_NAMES[p['backbone']]} | {p['best']['C']} | {p['cv_installed_macro_f1']:.3f} | "
                  f"{p['cv_installed_accuracy']:.3f} | `{p['run'].name}` |")
    cr = ["| Backbone | Crop | Best configuration | CV macro-F1, installed (3-epoch avg) | CV accuracy, installed | Configs tried | Run |",
          "|---|---|---|---|---|---|---|"]
    for c in cnns:
        cr.append(f"| {BACKBONE_NAMES[c['backbone']]} | {c['crop']} | `{json.dumps(c['best'])}` | {c['cv_installed_macro_f1_smoothed']:.3f} | "
                  f"{c['cv_installed_accuracy']:.3f} | {c['n_configs_tried']} | `{c['run'].name}` |")
    hog = sorted(RESULTS_DIR.glob("*_hog_svm_v2"))[-1]
    sel = {"hog_svm": hog, "linear_probe": probe["run"], "cnn_transfer": best["run"]}
    names = {"hog_svm": "HOG + SVM", "linear_probe": f"Linear probe ({BACKBONE_NAMES[probe['backbone']]})",
             "cnn_transfer": f"Fine-tuned {BACKBONE_NAMES[best['backbone']]}"}
    per = {m: json.loads((r / "cv_oof_metrics.json").read_text())["per_class"] for m, r in sel.items()}
    st = ["| Model | Run | CV macro-F1, installed | CV accuracy, installed |", "|---|---|---|---|"]
    for m, r in sel.items():
        s = _summary(r)
        st.append(f"| {names[m]} | `{r.name}` | {s['cv_installed_macro_f1']:.3f} | {s['cv_installed_accuracy']:.3f} |")
    pc = ["| Class | " + " | ".join(f"{names[m]} F1" for m in sel) + " | Images |", "|---|" + "---|" * (len(sel) + 1)]
    for c in CLASSES:
        pc.append(f"| {c} | " + " | ".join(f"{per[m][c]['f1']:.3f}" for m in sel) + f" | {per['cnn_transfer'][c]['support']} |")
    return f"""
## v3: stronger pretrained backbones (rule fixed in `report/v3_plan.md` before any run)

Same development pool and the same 5 grouped folds as v2; no test data used.

Step 1, frozen features + logistic regression (10 values of C each):

{chr(10).join(pr)}

Steps 2-3, fine-tuned candidates on the shared folds (v2 runs included). `tta` = horizontal-flip
averaging at prediction time, scored inside the same CV:

{chr(10).join(cr)}

Selected by the rule: Model 3 = `{best['run'].name}`; Model 2 = the probe on the same backbone
(`{probe['run'].name}`); Model 1 = v2 HOG + SVM. CV scores of a selected candidate are slightly
optimistic (best of several); `test_own` gives the unbiased number.

{chr(10).join(st)}

Out-of-fold per-class F1 of the selected v3 models (all dev images; CNN without its 3-epoch smoothing):

{chr(10).join(pc)}

Figure: `report/figures/v3_cv_candidates.png`.
"""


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

{v2_section()}{v3_section(out)}"""
    (out / "results_tables.md").write_text(text)
    print(f"wrote {out.relative_to(ROOT)}/results_tables.md and figures/")


if __name__ == "__main__":
    main()
