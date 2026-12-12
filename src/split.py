"""Grouped train/val/test splits and the cross-split near-duplicate check.

Rules (from CLAUDE.md):
- Test (test_source: web, the current setting): whole photographer groups
  of installed web photos, drawn at random with a fixed seed until every
  class has `test_images_per_class` images. Only labels, contexts and group
  sizes are used; no image is opened for this choice. Groups with any
  isolated photo, or too many photos of one class, are not eligible.
- Test (test_source: own): Quan's own photos of the bikes in `test_bike_ids`.
- Train/val = every other labeled image, split by StratifiedGroupKFold
  grouped on bike_id, with a fixed seed. Groups that share a part_id (a part
  moved between bikes) or a near-duplicate image are merged first.
- Val is drawn from groups that contain installed photos (the test set is
  installed parts); isolated-only groups always go to train.
- Reports the installed share per class and split, and checks the test-set
  minimums (images, bikes, parts per class; max share of one part) from
  manifest counts only, without opening any test image.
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
    RESULTS_DIR,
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
    """Group id per row: bike_id, merged across shared part_ids and near-duplicate images."""
    uf = UnionFind()
    for b in df["bike_id"]:
        uf.find(b)
    if "part_id" in df:
        for _, bikes in df[df["part_id"] != ""].groupby("part_id")["bike_id"]:
            first = bikes.iloc[0]
            for b in bikes.iloc[1:]:
                uf.union(first, b)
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

    # Val candidates: groups with at least one installed photo. Isolated-only
    # groups go straight to train. Val is then 1/n_splits of the installed
    # pool, so the absolute val size depends on how many installed groups exist.
    candidate = pool.copy()
    if "context" in df:
        installed_groups = set(groups[pool & (df["context"] == "installed")])
        has_installed = groups.isin(installed_groups)
        if len(installed_groups) >= n_splits:
            candidate = pool & has_installed
    split[pool & ~candidate] = "train"

    y = df.loc[candidate, "label"].to_numpy()
    g = groups[candidate].to_numpy()
    if len(set(g)) < n_splits:
        raise SystemExit(f"only {len(set(g))} groups in train/val; need at least {n_splits}")
    val_mask = choose_val_fold(y, g, n_splits, seed)
    split[candidate] = np.where(val_mask, "val", "train")
    return split


def cap_isolated_in_train(df: pd.DataFrame, split: pd.Series, min_share: float, seed: int) -> pd.Series:
    """Hold out random isolated train photos until each class's train set is >= min_share installed.

    TA feedback: train must be mostly installed photos. Web sources give many
    product-style (isolated) shots of some parts, so for those classes a
    seeded random subset of the isolated train photos is left out of every
    split (split ""). Installed photos, val and test are never touched, and
    dropping images cannot create leakage.
    """
    split = split.copy()
    rng = np.random.default_rng(seed)
    for cls in CLASSES:
        in_train = (split == "train") & (df["label"] == cls)
        n_inst = int((in_train & (df["context"] == "installed")).sum())
        iso_idx = df.index[in_train & (df["context"] == "isolated")]
        max_iso = int(np.floor(n_inst * (1 - min_share) / min_share))
        if len(iso_idx) > max_iso:
            drop = rng.choice(np.array(sorted(iso_idx)), size=len(iso_idx) - max_iso, replace=False)
            split[drop] = ""
    return split


def select_web_test_groups(df: pd.DataFrame, groups: pd.Series, cfg: dict, seed: int) -> list[str]:
    """Pick whole groups for the web test set.

    Eligible: web groups whose labeled photos are all installed and whose
    per-class count is at most max_part_share * target (so no photographer
    dominates a class). Groups are shuffled with the seed and taken while
    they add a class that is still below target; groups that only add
    classes already at target are skipped.
    """
    target: int = cfg["test_images_per_class"]
    cap = int(cfg["test_minimums"]["max_part_share"] * target)
    d = df.assign(group=groups.values)
    stats = d.groupby("group").agg(
        web=("source", lambda s: bool((s != "own").all())),
        all_installed=("context", lambda s: bool((s == "installed").all())),
    )
    counts = d.groupby(["group", "label"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    eligible = stats.index[stats["web"] & stats["all_installed"] & (counts.max(axis=1) <= cap)]
    order = np.random.default_rng(seed).permutation(sorted(eligible))
    have = pd.Series(0, index=CLASSES)
    chosen: list[str] = []
    for g in order:
        c = counts.loc[g]
        if ((c > 0) & (have < target)).any():
            chosen.append(g)
            have += c
        if (have >= target).all():
            break
    return chosen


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
    """Per-class counts and installed share for train/val. Test: total only."""
    summary: dict = {}
    for s in ["train", "val"]:
        part = df[df["split"] == s]
        inst = part[part["context"] == "installed"]
        per_class = {c: int((part["label"] == c).sum()) for c in CLASSES}
        inst_class = {c: int((inst["label"] == c).sum()) for c in CLASSES}
        summary[s] = {
            "images": int(len(part)),
            "groups": int(part["bike_id"].nunique()),
            "per_class": per_class,
            "installed_per_class": inst_class,
            "installed_share_per_class": {
                c: round(inst_class[c] / per_class[c], 3) if per_class[c] else None for c in CLASSES
            },
        }
    summary["test"] = {"images": int((df["split"] == "test").sum())}
    summary["excluded"] = {
        "ambiguous": int((df["label"] == AMBIGUOUS).sum()),
        "unlabeled": int((df["label"] == "").sum()),
    }
    return summary


def check_installed_share(summary: dict, min_share: float) -> list[str]:
    """Classes whose train installed share is below the target."""
    return [
        f"train {c}: installed share {v:.0%} < {min_share:.0%}"
        for c, v in summary["train"]["installed_share_per_class"].items()
        if v is not None and v < min_share
    ]


def check_test_set(df: pd.DataFrame, test_mask: pd.Series, mins: dict) -> tuple[dict, list[str]]:
    """Check the frozen test set's minimums from manifest columns only.

    Uses label, bike_id, part_id, and context counts. Never opens, lists, or
    prints a test image path.
    """
    t = df[test_mask & df["label"].isin(CLASSES)]
    report: dict = {
        "images": int(len(t)),
        "bikes": int(t["bike_id"].nunique()),
        "non_installed": int((t["context"] != "installed").sum()),
        "per_class": {},
    }
    fails: list[str] = []
    if report["bikes"] < mins["bikes"]:
        fails.append(f"test bikes: {report['bikes']} < {mins['bikes']}")
    if report["non_installed"]:
        fails.append(f"test has {report['non_installed']} images not marked installed")
    for c in CLASSES:
        tc = t[t["label"] == c]
        n = len(tc)
        top_share = float(tc["part_id"].value_counts().iloc[0] / n) if n else 0.0
        row = {
            "images": int(n),
            "bikes": int(tc["bike_id"].nunique()),
            "parts": int(tc["part_id"].nunique()),
            "max_part_share": round(top_share, 3),
        }
        report["per_class"][c] = row
        if n < mins["images_per_class"]:
            fails.append(f"test {c}: {n} images < {mins['images_per_class']}")
        if row["parts"] < mins["parts_per_class"]:
            fails.append(f"test {c}: {row['parts']} distinct parts < {mins['parts_per_class']}")
        if n and top_share > mins["max_part_share"]:
            fails.append(f"test {c}: one part supplies {top_share:.0%} > {mins['max_part_share']:.0%}")
    return report, fails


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


def cap_new_isolated(df: pd.DataFrame, split: pd.Series, new: pd.Series, min_share: float, seed: int) -> pd.Series:
    """Like cap_isolated_in_train, but only NEW isolated train rows may be held out."""
    split = split.copy()
    rng = np.random.default_rng(seed)
    for cls in CLASSES:
        in_train = (split == "train") & (df["label"] == cls)
        n_inst = int((in_train & (df["context"] == "installed")).sum())
        n_iso = int((in_train & (df["context"] == "isolated")).sum())
        max_iso = int(np.floor(n_inst * (1 - min_share) / min_share))
        droppable = df.index[in_train & (df["context"] == "isolated") & new]
        excess = min(n_iso - max_iso, len(droppable))
        if excess > 0:
            split[rng.choice(np.array(sorted(droppable)), size=excess, replace=False)] = ""
    return split


def append_new(df: pd.DataFrame, cfg: dict, run_dir: Path) -> pd.DataFrame:
    """Add labeled rows that have no split yet to train/val. Never moves an existing row.

    - A new row whose group (photographer, merged with pHash near-duplicates)
      already has rows in train or val joins that split.
    - A new row whose group touches the frozen test set is EXCLUDED (left
      without a split): test photographers never appear in train/val.
    - Brand-new groups are split train/val like the original split (seeded).
    - New isolated train photos are held out if needed to keep train >= the
      installed share. Rows held out earlier stay held out.
    """
    seed = cfg["seed"]
    usable = df[df["label"].isin(CLASSES)].copy()
    held_before = set()
    for f in sorted(RESULTS_DIR.glob("*_split/isolated_held_out.csv")):
        held_before |= set(pd.read_csv(f)["image_path"])
    new = (usable["split"] == "") & ~usable["image_path"].isin(held_before)
    if not new.any():
        raise SystemExit("nothing to append: no labeled rows without a split")
    hashes = compute_phashes(list(usable["image_path"]))
    pairs = near_duplicate_pairs(hashes, cfg["phash_threshold"])
    groups = build_groups(usable, pairs)

    old = usable["split"].isin(["train", "val", "test", "test_own", "test_own2"])
    group_split = usable[old].groupby(groups[old])["split"].agg(lambda s: sorted(set(s)))
    split = usable["split"].copy()
    excluded = []
    for idx in usable.index[new]:
        g = groups[idx]
        if g in group_split.index:
            ss = group_split[g]
            if "test" in ss or "test_own" in ss or "test_own2" in ss:
                excluded.append(idx)
            elif len(ss) == 1:
                split[idx] = ss[0]
            else:
                raise SystemExit(f"group {g} already spans {ss}; refusing to guess")
    fresh = new & ~groups.isin(group_split.index)
    if fresh.any():
        sub = usable[fresh]
        split[fresh] = assign_splits(sub, groups[fresh], [], cfg["val_fraction"], seed)
    if cfg.get("cap_isolated_in_train", False):
        before = split.copy()
        split = cap_new_isolated(usable, split, new, cfg["min_installed_share"], seed)
        held = usable.loc[(before != "") & (split == ""), ["image_path", "label", "context"]]
        held.to_csv(run_dir / "isolated_held_out.csv", index=False)
        print(f"held out {len(held)} new isolated train photos to keep train >= {cfg['min_installed_share']:.0%} installed")
    usable.loc[excluded, ["image_path", "label", "bike_id"]].to_csv(run_dir / "excluded_test_groups.csv", index=False)
    print(f"appended: {int((split[new] == 'train').sum())} train, {int((split[new] == 'val').sum())} val; "
          f"excluded {len(excluded)} rows from test photographers/near-duplicates of test")
    unchanged = (split[old] == usable.loc[old, "split"]).all()
    assert unchanged, "an existing split row changed"
    out = df.copy()
    out.loc[usable.index, "split"] = split
    return out


def materialize_dev(df: pd.DataFrame) -> None:
    """Rebuild data/train and data/val links only (test folders are never touched)."""
    for s in ("train", "val"):
        out = DATA_DIR / s
        if out.exists():
            if any(p.is_file() and not p.is_symlink() for p in out.rglob("*")):
                raise SystemExit(f"data/{s}/ contains real files, not symlinks; refusing to touch it")
            shutil.rmtree(out)
    for row in df[df["split"].isin(["train", "val"])].itertuples():
        src = ROOT / row.image_path
        dst = DATA_DIR / row.split / row.label / f"{row.bike_id}__{src.name}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(src, dst.parent), dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/split.yaml")
    parser.add_argument("--check-only", action="store_true", help="only run the duplicate check on existing splits")
    parser.add_argument("--force", action="store_true", help="overwrite existing splits")
    parser.add_argument("--append", action="store_true",
                        help="add newly labeled rows to train/val only; existing splits (incl. test) never change")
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

    if args.append:
        df = append_new(df, cfg, run_dir)
        cross = run_check(df, threshold, run_dir)
        if len(cross):
            raise SystemExit(f"BUG: {len(cross)} near-duplicate pairs cross splits; see {run_dir}/cross_split_duplicates.csv")
        problems = validate_manifest(df)
        if problems:
            raise SystemExit(f"post-append validation failed: {problems}")
        save_manifest(df)
        materialize_dev(df)
        report_and_save(df, split_summary(df), cfg, run_dir)
        return

    if args.check_only:
        cross = run_check(df, threshold, run_dir)
        report_and_save(df, split_summary(df), cfg, run_dir)
        if len(cross):
            raise SystemExit(f"BUG: {len(cross)} near-duplicate pairs cross splits; see {run_dir}/cross_split_duplicates.csv")
        print("OK, no cross-split duplicates.")
        return

    test_source: str = cfg.get("test_source", "own")
    if test_source == "own":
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
    if test_source == "web":
        test_groups = set(select_web_test_groups(usable, groups, cfg, seed))
        test_bike_ids = sorted(set(usable.loc[groups.isin(test_groups), "bike_id"]))
        print(f"web test: {len(test_groups)} photographer groups drawn")

    # A test image that near-duplicates a non-test image is a leak we can't fix by grouping.
    test_paths = set(usable.loc[usable["bike_id"].isin(test_bike_ids), "image_path"])
    leaks = [(a, b) for a, b, _ in pairs if (a in test_paths) != (b in test_paths)]
    if leaks:
        pd.DataFrame(leaks, columns=["path_a", "path_b"]).to_csv(run_dir / "test_leaks.csv", index=False)
        raise SystemExit(f"BUG: {len(leaks)} test images near-duplicate train/val images; see {run_dir}/test_leaks.csv")

    df["split"] = ""
    split = assign_splits(usable, groups, test_bike_ids, cfg["val_fraction"], seed)
    if cfg.get("cap_isolated_in_train", False):
        capped = cap_isolated_in_train(usable, split, cfg["min_installed_share"], seed)
        held_out = usable.loc[(split != "") & (capped == ""), ["image_path", "label", "context"]]
        held_out.to_csv(run_dir / "isolated_held_out.csv", index=False)
        print(f"held out {len(held_out)} isolated train photos to keep train >= {cfg['min_installed_share']:.0%} installed")
        split = capped
    df.loc[usable.index, "split"] = split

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
    summary["merged_groups"] = int(usable["bike_id"].nunique() - groups.nunique())
    report_and_save(df, summary, cfg, run_dir)


def report_and_save(df: pd.DataFrame, summary: dict, cfg: dict, run_dir: Path) -> None:
    """Print train/val tables, installed-share and test-minimum checks; save JSON."""
    warnings = check_installed_share(summary, cfg.get("min_installed_share", 0.6))
    test_report, test_fails = check_test_set(df, df["split"] == "test", cfg["test_minimums"])
    summary["test"] = test_report
    summary["warnings"] = warnings
    summary["test_minimum_failures"] = test_fails
    write_json(summary, run_dir / "split_summary.json")

    tr, va = summary["train"], summary["val"]
    print(f"train: {tr['images']} images, {tr['groups']} groups")
    print(f"val:   {va['images']} images, {va['groups']} groups")
    print(f"{'class':<16}{'train':>7}{'inst%':>7}{'val':>7}{'val_inst':>9}")
    for c in CLASSES:
        share = tr["installed_share_per_class"][c]
        share_s = f"{share:.0%}" if share is not None else "-"
        print(f"{c:<16}{tr['per_class'][c]:>7}{share_s:>7}{va['per_class'][c]:>7}{va['installed_per_class'][c]:>9}")
    print(f"test: {test_report['images']} images, {test_report['bikes']} bikes (counts only, frozen)")
    print(f"{'class':<16}{'images':>7}{'bikes':>7}{'parts':>7}{'max_part':>9}")
    for c, r in test_report["per_class"].items():
        print(f"{c:<16}{r['images']:>7}{r['bikes']:>7}{r['parts']:>7}{r['max_part_share']:>9.0%}")
    print(f"excluded: {summary['excluded']}")
    for w in warnings:
        print(f"WARNING: {w}")
    for f in test_fails:
        print(f"TEST MINIMUM NOT MET: {f}")
    print(f"results in {run_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
