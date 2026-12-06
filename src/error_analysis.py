"""Error analysis from saved prediction CSVs (no image is opened here).

For each model in an evaluation run: the most frequent (true, predicted)
confusion pairs, accuracy by context, the parts (part_id) with the most
errors, and images that every model got wrong. Also builds labeled contact
sheets of misclassified images per pair, from the links evaluate.py made.

Usage:
    python -m src.error_analysis --eval-dir results/<timestamp>_evaluate_test [--sheets]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.common import ROOT, write_json


def analyze(pred: pd.DataFrame, top: int = 10) -> dict:
    wrong = pred[~pred["correct"]]
    pairs = wrong.groupby(["label", "pred"]).size().sort_values(ascending=False).head(top)
    by_part = wrong.groupby("part_id").size().sort_values(ascending=False).head(top)
    return {
        "n": int(len(pred)),
        "n_wrong": int(len(wrong)),
        "top_confusions": [{"true": t, "pred": p, "count": int(c)} for (t, p), c in pairs.items()],
        "accuracy_by_context": {k: round(float(v), 4) for k, v in pred.groupby("context")["correct"].mean().items()},
        "parts_with_most_errors": {k: int(v) for k, v in by_part.items()},
    }


def make_sheets(mis_dir: Path, out_dir: Path, per_sheet: int = 12) -> None:
    from PIL import Image, ImageDraw, ImageOps

    tile = 256
    for pair_dir in sorted(p for p in mis_dir.iterdir() if p.is_dir()):
        files = sorted(pair_dir.iterdir())[:per_sheet]
        cols = 4
        rows = (len(files) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile, rows * tile + 30), "white")
        ImageDraw.Draw(sheet).text((6, 8), pair_dir.name.replace("__", "  predicted as  "), fill="black")
        for i, f in enumerate(files):
            with Image.open(f) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((tile - 4, tile - 4))
            sheet.paste(im, ((i % cols) * tile + 2, 30 + (i // cols) * tile + 2))
        sheet.save(out_dir / f"{mis_dir.name}_{pair_dir.name}.jpg", quality=85)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--sheets", action="store_true", help="also build contact sheets of misclassified images")
    args = ap.parse_args()
    eval_dir = ROOT / args.eval_dir
    out_dir = eval_dir / "error_analysis"
    out_dir.mkdir(exist_ok=True)

    preds = {p.name.replace("_predictions.csv", ""): pd.read_csv(p) for p in sorted(eval_dir.glob("*_predictions.csv"))}
    report = {m: analyze(df) for m, df in preds.items()}
    if len(preds) > 1:
        merged = None
        for m, df in preds.items():
            d = df[["image_path", "label", "correct"]].rename(columns={"correct": m})
            merged = d if merged is None else merged.merge(d, on=["image_path", "label"])
        all_wrong = merged[~merged[list(preds)].any(axis=1)]
        all_wrong.to_csv(out_dir / "wrong_for_all_models.csv", index=False)
        report["wrong_for_all_models"] = int(len(all_wrong))
        report["wrong_for_all_models_by_class"] = {k: int(v) for k, v in all_wrong["label"].value_counts().items()}
    write_json(report, out_dir / "error_analysis.json")
    if args.sheets and (eval_dir / "misclassified").exists():
        for mis in sorted((eval_dir / "misclassified").iterdir()):
            make_sheets(mis, out_dir)
    print(f"wrote {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
