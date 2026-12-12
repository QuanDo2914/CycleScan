"""Freeze the second test set, test_own, from your own photos.

Run this after `python -m src.build_manifest` and after labeling your own
photos. It never changes train, val, or test, and never retrains anything.

Which rows become test_own: labeled (one of the 8 classes), source=own,
context=installed, and not yet in any split. A bike that already has photos
in train/val/test cannot also be in test_own.

Checks (it stops and changes nothing if one fails):
- near-duplicates (pHash) between a test_own image and any image in
  train/val/test
- the same test minimums as the web test set (configs/split.yaml), from
  manifest counts only; no image is opened except to hash it

Then it writes split=test_own into data/manifest.csv, creates the
data/test_own/<class>/ links, and saves a summary in results/<ts>_test_own/.
Evaluate once with: python -m src.evaluate --config configs/evaluate_own.yaml

Usage:
    python -m src.add_test_own --config configs/test_own.yaml [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import shutil

import pandas as pd

from src.common import CLASSES, DATA_DIR, ROOT, load_config, load_manifest, make_run_dir, save_manifest, validate_manifest, write_json
from src.split import check_test_set, compute_phashes, near_duplicate_pairs


USED = ["train", "val", "test", "test_own", "test_own2"]


def candidates(df: pd.DataFrame) -> pd.Series:
    """Rows that may join test_own."""
    return (df["source"] == "own") & df["label"].isin(CLASSES) & (df["context"] == "installed") & (df["split"] == "")


def bikes_already_used(df: pd.DataFrame, mask: pd.Series) -> list[str]:
    used = set(df.loc[df["split"].isin(USED), "bike_id"])
    return sorted(set(df.loc[mask, "bike_id"]) & used)


def leaks(df: pd.DataFrame, mask: pd.Series, threshold: int) -> list[tuple[str, str, int]]:
    """Near-duplicate pairs between a test_own candidate and an image already in a split."""
    own = set(df.loc[mask, "image_path"])
    rest = set(df.loc[df["split"].isin(USED), "image_path"])
    pairs = near_duplicate_pairs(compute_phashes(sorted(own | rest)), threshold)
    return [(a, b, d) for a, b, d in pairs if (a in own) != (b in own)]


def materialize_own(df: pd.DataFrame, name: str) -> None:
    out = DATA_DIR / name
    if out.exists():
        raise SystemExit(f"data/{name}/ already exists: {name} is frozen")
    for row in df[df["split"] == name].itertuples():
        src = ROOT / row.image_path
        dst = out / row.label / f"{row.bike_id}__{src.name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(src, dst.parent), dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/split.yaml")
    ap.add_argument("--dry-run", action="store_true", help="check and print counts, write nothing")
    args = ap.parse_args()
    cfg = load_config(args.config)

    df = load_manifest()
    problems = validate_manifest(df)
    if problems:
        raise SystemExit(f"fix the manifest first: {problems[:5]}")
    name = cfg.get("split_name", "test_own")  # test_own2: a later, separately scored batch
    if name not in ("test_own", "test_own2"):
        raise SystemExit(f"unknown split_name {name}")
    if (df["split"] == name).any():
        raise SystemExit(f"{name} already exists in the manifest: it is frozen")
    mask = candidates(df)
    if not mask.any():
        raise SystemExit("no labeled, installed own photos without a split; run build_manifest and label them first")

    reused = bikes_already_used(df, mask)
    if reused:
        raise SystemExit(f"these bikes already have photos in train/val/test: {reused}")
    report, fails = check_test_set(df, mask, cfg.get("test_own_minimums", cfg["test_minimums"]))
    print(f"{name} candidates: {report['images']} images, {report['bikes']} bikes")
    print(f"{'class':<16}{'images':>7}{'bikes':>7}{'parts':>7}{'max_part':>9}")
    for c, r in report["per_class"].items():
        print(f"{c:<16}{r['images']:>7}{r['bikes']:>7}{r['parts']:>7}{r['max_part_share']:>9.0%}")
    for f in fails:
        print(f"TEST MINIMUM NOT MET: {f}")

    found = leaks(df, mask, cfg["phash_threshold"])
    if found:
        print(f"BUG: {len(found)} own photos near-duplicate images already in train/val/test")
    if args.dry_run:
        print("dry run: nothing written")
        return
    if found:
        raise SystemExit("remove or relabel those photos as ambiguous, then rerun")
    if fails:
        raise SystemExit("collect more photos until the minimums are met (or ask Quan to accept a smaller test_own)")

    run_dir = make_run_dir(name)
    shutil.copy(args.config, run_dir / "config.yaml")
    df.loc[mask, "split"] = name
    save_manifest(df)
    materialize_own(df, name)
    write_json(report, run_dir / f"{name}_summary.json")
    print(f"{name} frozen; summary in {os.path.relpath(run_dir, ROOT)}")


if __name__ == "__main__":
    main()
