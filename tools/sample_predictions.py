"""Figure of randomly sampled out-of-fold predictions from one CV run (no test data).

Each image was predicted by the fold model that never saw its photographer group,
so these are honest held-out examples from the development pool. Installed photos
only, sampled with a fixed seed (not picked by hand). Credits (creator, license,
source URL) are written next to the figure.

Usage:
    python -m tools.sample_predictions --run results/<run> --n 10 --seed 441
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import pandas as pd

from src.common import ROOT
from src.dataset import open_rgb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=441)
    ap.add_argument("--out", default="report/figures/random_oof_examples.png")
    args = ap.parse_args()

    run = ROOT / args.run
    oof = pd.read_csv(run / "cv_oof_predictions.csv")
    assert not oof["image_path"].str.contains("/test").any()
    sample = oof[oof["context"] == "installed"].sample(args.n, random_state=args.seed).reset_index(drop=True)
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv").set_index("image_path")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 5
    rows = -(-args.n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.4 * rows))
    credits = []
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= len(sample):
            continue
        r = sample.iloc[i]
        im = open_rgb(ROOT / r.image_path)
        s = 512 / max(im.size)
        ax.imshow(im.resize((round(im.width * s), round(im.height * s))) if s < 1 else im)
        conf = r[f"score_{r.pred}"]
        mark = "correct" if r.correct else "WRONG"
        ax.set_title(f"{i + 1}. true: {r.label}\npred: {r.pred} ({conf:.0%}) {mark}", fontsize=9,
                     color="#191919" if r.correct else "#c0392b")
        m = manifest.loc[r.image_path]
        credits.append({"n": i + 1, "image_path": r.image_path, "true": r.label, "pred": r.pred,
                        "confidence": round(float(conf), 4), "correct": bool(r.correct),
                        "creator": m.get("bike_id", ""), "license": m.get("license", ""), "notes": m.get("notes", "")})
    acc = sample["correct"].mean()
    fig.suptitle(textwrap.fill(f"{args.n} random installed photos, out-of-fold predictions of {run.name} "
                               f"(seed {args.seed}; {acc:.0%} correct in this sample)", 110), fontsize=10)
    fig.tight_layout()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    pd.DataFrame(credits).to_csv(out.with_suffix(".csv"), index=False)
    print(f"wrote {out.relative_to(ROOT)} and {out.with_suffix('.csv').relative_to(ROOT)}; {acc:.0%} correct")


if __name__ == "__main__":
    main()
