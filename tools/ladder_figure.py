"""Model-ladder figure: the three models and what each step isolates (numbers from results/)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ev = json.loads((ROOT / "results/20261211-161615_evaluate_test_own/summary.json").read_text())["models"]
cv = {m: json.loads((ROOT / f"results/{r}/summary.json").read_text())["cv_installed_macro_f1"] for m, r in {
    "hog_svm": "20261206-154322_hog_svm_v2", "linear_probe": "20261206-175203_linear_probe_v3_convnext_tiny",
    "cnn_transfer": "20261206-175717_cnn_transfer_v3_convnext_tiny"}.items()}
boxes = [("hog_svm", "1. HOG + SVM", "hand-made edge features\nno pretraining", "#9aa5b1"),
         ("linear_probe", "2. Linear probe", "frozen ConvNeXt-T features\n+ logistic regression", "#6b8fc7"),
         ("cnn_transfer", "3. Fine-tuned ConvNeXt-T", "features adapted to bikes\n(2-stage fine-tuning)", "#2a6fdb")]
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.set_xlim(0, 11); ax.set_ylim(0, 3.6); ax.axis("off")
for i, (m, title, sub, color) in enumerate(boxes):
    x = 0.2 + i * 3.8
    ax.add_patch(FancyBboxPatch((x, 0.2), 2.8, 2.4, boxstyle="round,pad=0.05", fc=color, ec="none", alpha=0.9))
    ax.text(x + 1.4, 2.25, title, ha="center", va="center", fontsize=12, weight="bold", color="white")
    ax.text(x + 1.4, 1.65, sub, ha="center", va="center", fontsize=9, color="white")
    ax.text(x + 1.4, 0.75, f"CV macro-F1 {cv[m]:.3f}\nown-photo accuracy {ev[m]['accuracy']:.3f}",
            ha="center", va="center", fontsize=9.5, color="white")
for i, label in enumerate(["better features\n(sig. on CV and both tests)", "adapting them to bikes\n(sig. on CV, p = 0.008)"]):
    x0 = 3.0 + i * 3.8
    ax.add_patch(FancyArrowPatch((x0 + 0.05, 1.4), (x0 + 0.95, 1.4), arrowstyle="-|>", mutation_scale=18, color="#333"))
    ax.text(x0 + 0.5, 2.75, label, ha="center", va="bottom", fontsize=9)
fig.tight_layout()
out = ROOT / "report/figures/model_ladder.png"
fig.savefig(out, dpi=160)
print(out.relative_to(ROOT))
