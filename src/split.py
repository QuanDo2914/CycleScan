"""Grouped train/val/test splits and the cross-split near-duplicate check.

Rules (from CLAUDE.md):
- Test = Quan's own photos of the bikes listed in `test_bike_ids` in the
  config. It is chosen by bike, never sampled at random.
- Train/val = every other labeled image, split by StratifiedGroupKFold
  grouped on bike_id, with a fixed seed.
- `ambiguous` and unlabeled images are excluded from all splits.
- Near-duplicate images (perceptual hash) are merged into one group before
  splitting, so they always land in the same split. After splitting, a
  full pHash check runs across all splits; any cross-split pair is a bug
  and stops the script.
- Test images are never displayed: output shows only the total test count.

Writes:
- the `split` column of data/manifest.csv
- data/train|val|test/<class>/<file> as relative symlinks to data/raw/
- results/<timestamp>_split/ with the config, summary JSON, and duplicate report

Usage:
    python -m src.split --config configs/split.yaml
    python -m src.split --config configs/split.yaml --check-only   # dup check on current splits
    python -m src.split --config configs/split.yaml --force        # re-split (asks Quan first!)
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from src.common import (
    AMBIGUOUS,
    CLASSES,
    DATA_DIR,
    ROOT,
    SPLITS,
    load_config,
    load_manifest,
    make_run_dir,
    save_manifest,
    set_seeds,
    validate_manifest,
    write_json,
)

HASH_CACHE = DATA_DIR / "phash_cache.csv"


# ---------------------------------------------------------------- hashing


def compute_phashes(paths: list[str], root: Path = ROOT, cache_path: Path = HASH_CACHE) -> dict[str, imagehash.ImageHash]:
    """pHash every image, reusing a cache keyed by path, size, and mtime."""
    cache: dict[tuple[str, int, int], str] = {}
    if cache_path.exists():
        c = pd.read_csv(cache_path, dtype={"path": str, "hash": str})
        cache = {(r.path, int(r.size), int(r.mtime)): r.hash for r in c.itertuples()}

    hashes: dict[str, imagehash.ImageHash] = {}
    for p in paths:
        st = (root / p).stat()
        key = (p, st.st_size, int(st.st_mtime))
        if key not in cache:
            with Image.open(root / p) as im:
                cache[key] = str(imagehash.phash(im.convert("RGB")))
        hashes[p] = imagehash.hex_to_hash(cache[key])
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [{"path": k[0], "size": k[1], "mtime": k[2], "hash": v} for k, v in cache.items()]
        pd.DataFrame(rows).to_csv(cache_path, index=False)
    return hashes


def near_duplicate_pairs(hashes: dict[str, imagehash.ImageHash], threshold: int) -> list[tuple[str, str, int]]:
    """All pairs with Hamming distance <= threshold. O(n^2), fine for a few thousand images."""
    paths = list(hashes)
    bits = np.array([hashes[p].hash.flatten() for p in paths], dtype=bool)
    pairs: list[tuple[str, str, int]] = []
    for i in range(len(paths)):
        if i + 1 >= len(paths):
            break
        dists = (bits[i + 1 :] != bits[i]).sum(axis=1)
        for j in np.nonzero(dists <= threshold)[0]:
            pairs.append((paths[i], paths[i + 1 + j], int(dists[j])))
    return pairs


# ---------------------------------------------------------------- grouping


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_groups(df: pd.DataFrame, dup_pairs: list[tuple[str, str, int]]) -> pd.Series:
    """Group id per row: bike_id, merged across near-duplicate images."""
    uf = UnionFind()
    for b in df["bike_id"]:
        uf.find(b)
    bike_of = dict(zip(df["image_path"], df["bike_id"]))
    for a, b, _ in dup_pairs:
        if a in bike_of and b in bike_of:
            uf.union(bike_of[a], bike_of[b])
    return df["bike_id"].map(uf.find)


def choose_val_fold(y: np.ndarray, groups: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """Return a boolean val mask.

    Of the n_splits candidate folds, take the one whose class proportions are
    closest to the overall proportions (label counts only, never model
    results), preferring folds that contain every class.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    overall = np.array([(y == c).mean() for c in CLASSES])
    best_mask, best_key = None, None
    for _, val_idx in sgkf.split(np.zeros(len(y)), y, groups):
        val_y = y[val_idx]
        props = np.array([(val_y == c).mean() for c in CLASSES])
        missing = int(sum((val_y == c).sum() == 0 and (y == c).sum() > 0 for c in CLASSES))
        key = (missing, float(np.abs(props - overall).max()))
        if best_key is None or key < best_key:
            best_key = key
            best_mask = np.zeros(len(y), dtype=bool)
            best_mask[val_idx] = True
    assert best_mask is not None
    return best_mask


def assign_splits(df: pd.DataFrame, groups: pd.Series, test_bike_ids: list[str], val_fraction: float, seed: int) -> pd.Series:
    """Return a split label per row ("" for excluded rows)."""
    split = pd.Series("", index=df.index)
    usable = df["label"].isin(CLASSES)
    is_test = df["bike_id"].isin(test_bike_ids)
    split[usable & is_test] = "test"

    pool = usable & ~is_test
    if pool.sum() == 0:
        return split
    n_splits = max(2, round(1 / val_fraction))
    y = df.loc[pool, "label"].to_numpy()
    g = groups[pool].to_numpy()
    if len(set(g)) < n_splits:
        raise SystemExit(f"only {len(set(g))} groups in train/val; need at least {n_splits}")
    val_mask = choose_val_fold(y, g, n_splits, seed)
    split[pool] = np.where(val_mask, "val", "train")
    return split


# ---------------------------------------------------------------- checks


def cross_split_duplicates(df: pd.DataFrame, dup_pairs: list[tuple[str, str, int]]) -> pd.DataFrame:
    split_of = dict(zip(df["image_path"], df["split"]))
    rows = []
    for a, b, d in dup_pairs:
        sa, sb = split_of.get(a, ""), split_of.get(b, "")
        if sa and sb and sa != sb:
            rows.append({"path_a": a, "split_a": sa, "path_b": b, "split_b": sb, "hamming": d})
    return pd.DataFrame(rows, columns=["path_a", "split_a", "path_b", "split_b", "hamming"])


def split_summary(df: pd.DataFrame) -> dict:
    """Per-class counts for train/val. Test: total only (it is frozen)."""
    summary: dict = {}
    for s in ["train", "val"]:
        part = df[df["split"] == s]
        summary[s] = {
            "images": int(len(part)),
            "groups": int(part["bike_id"].nunique()),
            "per_class": {c: int((part["label"] == c).sum()) for c in CLASSES},
        }
    summary["test"] = {"images": int((df["split"] == "test").sum())}
    summary["excluded"] = {
        "ambiguous": int((df["label"] == AMBIGUOUS).sum()),
        "unlabeled": int((df["label"] == "").sum()),
    }
    return summary


# ---------------------------------------------------------------- folders


def materialize(df: pd.DataFrame, force: bool) -> None:
    """Create data/<split>/<class>/<bike_id>__<file> symlinks to raw images."""
    for s in SPLITS:
        out = DATA_DIR / s
        if out.exists():
            real_files = [p for p in out.rglob("*") if p.is_file() and not p.is_symlink()]
            if real_files:
                raise SystemExit(f"data/{s}/ contains real files, not symlinks; refusing to touch it")
            if not force:
                raise SystemExit(f"data/{s}/ already exists; rerun with --force (ask Quan before re-splitting)")
            shutil.rmtree(out)
    for row in df[df["split"] != ""].itertuples():
        src = ROOT / row.image_path
        dst = DATA_DIR / row.split / row.label / f"{row.bike_id}__{src.name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(src, dst.parent), dst)


# ---------------------------------------------------------------- main


def run_check(df: pd.DataFrame, threshold: int, run_dir: Path) -> pd.DataFrame:
    assigned = df[df["split"] != ""]
    hashes = compute_phashes(list(assigned["image_path"]))
    pairs = near_duplicate_pairs(hashes, threshold)
    cross = cross_split_duplicates(df, pairs)
    cross.to_csv(run_dir / "cross_split_duplicates.csv", index=False)
    within = len(pairs) - len(cross)
    print(f"near-duplicate pairs (hamming <= {threshold}): {len(pairs)} total, {within} within a split, {len(cross)} across splits")
    return cross


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/split.yaml")
    parser.add_argument("--check-only", action="store_true", help="only run the duplicate check on existing splits")
    parser.add_argument("--force", action="store_true", help="overwrite existing splits")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed: int = cfg["seed"]
    threshold: int = cfg["phash_threshold"]
    test_bike_ids: list[str] = cfg.get("test_bike_ids") or []
    set_seeds(seed)

    df = load_manifest()
    problems = validate_manifest(df)
    if problems:
        for p in problems:
            print(f"ERROR: {p}")
        raise SystemExit("fix the manifest first")

    run_dir = make_run_dir("split_check" if args.check_only else "split")
    shutil.copy(args.config, run_dir / "config.yaml")

    if args.check_only:
        cross = run_check(df, threshold, run_dir)
        write_json(split_summary(df), run_dir / "split_summary.json")
        if len(cross):
            raise SystemExit(f"BUG: {len(cross)} near-duplicate pairs cross splits; see {run_dir}/cross_split_duplicates.csv")
        print(f"OK, no cross-split duplicates. Results in {run_dir.relative_to(ROOT)}")
        return

    if not test_bike_ids:
        raise SystemExit("set test_bike_ids in the config (your own test bikes) before splitting")
    unknown = set(test_bike_ids) - set(df["bike_id"])
    if unknown:
        raise SystemExit(f"test_bike_ids not in manifest: {sorted(unknown)}")
    if (df.loc[df["bike_id"].isin(test_bike_ids), "source"] != "own").any():
        raise SystemExit("test bikes must be your own photos (source=own)")
    if (df["split"] != "").any() and not args.force:
        raise SystemExit("manifest already has splits; rerun with --force only after Quan approves re-splitting")

    # Hash every usable image, merge near-duplicates into the same group.
    usable = df[df["label"].isin(CLASSES)].copy()
    hashes = compute_phashes(list(usable["image_path"]))
    pairs = near_duplicate_pairs(hashes, threshold)
    groups = build_groups(usable, pairs)

    # A test image that near-duplicates a non-test image is a leak we can't fix by grouping.
    test_paths = set(usable.loc[usable["bike_id"].isin(test_bike_ids), "image_path"])
    leaks = [(a, b) for a, b, _ in pairs if (a in test_paths) != (b in test_paths)]
    if leaks:
        pd.DataFrame(leaks, columns=["path_a", "path_b"]).to_csv(run_dir / "test_leaks.csv", index=False)
        raise SystemExit(f"BUG: {len(leaks)} test images near-duplicate train/val images; see {run_dir}/test_leaks.csv")

    df["split"] = ""
    df.loc[usable.index, "split"] = assign_splits(usable, groups, test_bike_ids, cfg["val_fraction"], seed)

    # Independent post-split check over every assigned image.
    cross = run_check(df, threshold, run_dir)
    if len(cross):
        raise SystemExit(f"BUG: {len(cross)} near-duplicate pairs cross splits; see {run_dir}/cross_split_duplicates.csv")
    problems = validate_manifest(df)
    if problems:
        raise SystemExit(f"post-split validation failed: {problems}")

    save_manifest(df)
    materialize(df, args.force)

    summary = split_summary(df)
    summary["seed"] = seed
    summary["merged_duplicate_groups"] = int(usable["bike_id"].nunique() - groups.nunique())
    write_json(summary, run_dir / "split_summary.json")

    print(f"train: {summary['train']['images']} images, {summary['train']['groups']} groups")
    print(f"val:   {summary['val']['images']} images, {summary['val']['groups']} groups")
    print(f"test:  {summary['test']['images']} images (frozen, details hidden)")
    print(f"{'class':<16}{'train':>7}{'val':>7}")
    for c in CLASSES:
        print(f"{c:<16}{summary['train']['per_class'][c]:>7}{summary['val']['per_class'][c]:>7}")
    print(f"excluded: {summary['excluded']}")
    print(f"results in {run_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
