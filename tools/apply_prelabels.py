"""Write Claude's pre-labels into data/manifest.csv for Quan to review.

Input CSV columns: image_path, label, context, unsure (bool).
- Rows on the labeling sheets that are not in the input were judged off-topic
  (whole bikes, motorcycles, scenery, other parts): label `ambiguous`,
  note `off_topic`, so they are excluded from every split.
- Every row touched gets `label_src=claude_prelabel` in notes, plus
  `unsure` when the call was borderline, so Quan can review those first.
- Only rows with an empty label and no split are changed.

Usage:
    python tools/apply_prelabels.py --labels <csv> --index <sheets/index.csv>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import load_manifest, save_manifest, validate_manifest  # noqa: E402


def add_note(notes: str, extra: str) -> str:
    return f"{notes}; {extra}" if notes else extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--index", required=True, help="index.csv of the sheets that were reviewed")
    args = ap.parse_args()

    df = load_manifest()
    labels = pd.read_csv(args.labels).set_index("image_path")
    reviewed = set(pd.read_csv(args.index)["image_path"])
    open_rows = (df["label"] == "") & (df["split"] == "")
    n_lab = n_off = 0
    for i in df.index[open_rows & df["image_path"].isin(reviewed)]:
        p = df.at[i, "image_path"]
        if p in labels.index:
            r = labels.loc[p]
            df.at[i, "label"] = r["label"]
            df.at[i, "context"] = r["context"] if isinstance(r["context"], str) else ""
            note = "label_src=claude_prelabel" + ("; unsure" if bool(r["unsure"]) else "")
            n_lab += 1
        else:
            df.at[i, "label"] = "ambiguous"
            note = "label_src=claude_prelabel; off_topic"
            n_off += 1
        df.at[i, "notes"] = add_note(df.at[i, "notes"], note)
    problems = validate_manifest(df)
    if problems:
        raise SystemExit(f"not written: {problems}")
    save_manifest(df)
    print(f"labeled {n_lab}, off-topic {n_off}")


if __name__ == "__main__":
    main()
