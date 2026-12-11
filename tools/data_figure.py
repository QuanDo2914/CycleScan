"""Data figure for the report: curation funnel and per-class counts by split and context.
Reads data/manifest.csv only (counts; no image is opened).

Usage: python tools/data_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import CLASSES, ROOT  # noqa: E402

m = pd.read_csv(ROOT / "data" / "manifest.csv", keep_default_na=False)
web = m[m["source"] != "own"]
labeled = web[web["label"].isin(CLASSES)]
used = labeled[labeled["split"].isin(["train", "val", "test"])]
own = m[m["split"] == "test_own"]

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
steps = [("Web candidates\n(Commons, Openverse)", len(web)), ("Clear primary part\n(one of 8 classes)", len(labeled)),
         ("Used after installed\nshare cap", len(used)), ("Web test set\n(176 photographers)", int((used.split == "test").sum())),
         ("Own phone test set\n(55 bikes)", len(own))]
names, vals = zip(*steps)
bars = a.barh(range(len(vals))[::-1], vals, color=["#9aa5b1", "#6b8fc7", "#2a6fdb", "#e07b1a", "#c2410c"])
for bar, v in zip(bars, vals):
    a.text(bar.get_width() + 60, bar.get_y() + bar.get_height() / 2, f"{v:,}", va="center", fontsize=9)
a.set_yticks(range(len(vals))[::-1], names, fontsize=9)
a.set_xlim(0, max(vals) * 1.18)
a.set_title("Curation funnel", fontsize=11)
a.spines[["top", "right"]].set_visible(False)

parts = [("train", "installed", "#2a6fdb", None), ("train", "isolated", "#2a6fdb", "//"),
         ("val", "installed", "#7fb0f0", None), ("val", "isolated", "#7fb0f0", "//"),
         ("test", "installed", "#e07b1a", None), ("test_own", "installed", "#c2410c", None)]
both = pd.concat([used, own])
bottom = pd.Series(0, index=CLASSES)
for split, ctx, color, hatch in parts:
    n = both[(both.split == split) & (both.context == ctx)].groupby("label").size().reindex(CLASSES, fill_value=0)
    b.bar(CLASSES, n, bottom=bottom, color=color, hatch=hatch, edgecolor="white", label=f"{split}, {ctx}")
    bottom += n
b.set_xticks(range(len(CLASSES)), [c.replace("_", "\n") for c in CLASSES], fontsize=8)
b.set_ylabel("Images")
b.set_title("Images per class, by split and context (hatched = isolated product shot)", fontsize=11)
b.set_ylim(0, 255)
b.legend(fontsize=8, ncol=3, loc="upper left", frameon=False)
b.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
out = ROOT / "report" / "figures" / "data_overview.png"
fig.savefig(out, dpi=160)
print(out.relative_to(ROOT), dict(steps))
