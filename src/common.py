"""Shared constants and helpers for CycleScan.

Everything that more than one script needs (class names, paths, manifest
loading and validation, run folders) lives here so it is defined once.
"""

from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# Exact class names from CLAUDE.md. Do not add, rename, merge, or drop
# a class without Quan's approval.
CLASSES: list[str] = [
    "cassette",
    "rear_derailleur",
    "crankset",
    "brake_caliper",
    "brake_rotor",
    "pedal",
    "saddle",
    "handlebar",
]
AMBIGUOUS = "ambiguous"
VALID_LABELS: set[str] = set(CLASSES) | {AMBIGUOUS}
SPLITS: list[str] = ["train", "val", "test", "test_own", "test_own2"]
CONTEXTS: set[str] = {"installed", "isolated"}

MANIFEST_COLUMNS: list[str] = [
    "image_path",
    "label",
    "split",
    "bike_id",
    "part_id",
    "session_id",
    "context",
    "source",
    "license",
    "notes",
]

IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff"}

ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
MANIFEST_PATH: Path = DATA_DIR / "manifest.csv"
RESULTS_DIR: Path = ROOT / "results"


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def set_seeds(seed: int) -> None:
    """Seed Python and NumPy. PyTorch is seeded in its own module."""
    random.seed(seed)
    np.random.seed(seed)


def empty_manifest() -> pd.DataFrame:
    return pd.DataFrame(columns=MANIFEST_COLUMNS)


def load_manifest(path: Path = MANIFEST_PATH) -> pd.DataFrame:
    """Read the manifest with every column as a string (blank = "")."""
    if not path.exists():
        return empty_manifest()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest is missing columns: {missing}")
    return df[MANIFEST_COLUMNS]


def save_manifest(df: pd.DataFrame, path: Path = MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df[MANIFEST_COLUMNS].sort_values("image_path").reset_index(drop=True)
    df.to_csv(path, index=False)


def validate_manifest(df: pd.DataFrame, root: Path = ROOT) -> list[str]:
    """Return a list of problems. An empty list means the manifest is valid.

    Messages never include image paths, so this is safe to print even when
    test images are present.
    """
    problems: list[str] = []
    dupes = df["image_path"].duplicated().sum()
    if dupes:
        problems.append(f"{dupes} duplicated image_path rows")

    bad_labels = sorted(set(df.loc[df["label"] != "", "label"]) - VALID_LABELS)
    if bad_labels:
        problems.append(f"unknown labels: {bad_labels} (allowed: {sorted(VALID_LABELS)})")

    bad_splits = sorted(set(df.loc[df["split"] != "", "split"]) - set(SPLITS))
    if bad_splits:
        problems.append(f"unknown splits: {bad_splits}")

    for col in ["bike_id", "session_id", "source"]:
        n = (df[col] == "").sum()
        if n:
            problems.append(f"{n} rows have an empty {col}")
    n_no_part = (df["label"].isin(CLASSES) & (df["part_id"] == "")).sum()
    if n_no_part:
        problems.append(f"{n_no_part} labeled rows have an empty part_id")

    bad_ctx = sorted(set(df.loc[df["context"] != "", "context"]) - CONTEXTS)
    if bad_ctx:
        problems.append(f"unknown context values: {bad_ctx} (allowed: {sorted(CONTEXTS)})")
    n_no_ctx = (df["label"].isin(CLASSES) & (df["context"] == "")).sum()
    if n_no_ctx:
        problems.append(f"{n_no_ctx} labeled rows have no context (installed/isolated)")

    web = df["source"] != "own"
    n_no_license = (web & (df["license"] == "")).sum()
    if n_no_license:
        problems.append(f"{n_no_license} web rows have no license")
    n_no_url = (web & ~df["source"].str.startswith("http")).sum()
    if n_no_url:
        problems.append(f"{n_no_url} web rows have no source URL")

    n_missing = sum(not (root / p).exists() for p in df["image_path"])
    if n_missing:
        problems.append(f"{n_missing} manifest rows point to missing files")

    # Grouping invariant: a bike_id (and a part_id) must never be spread over several splits.
    assigned = df[df["split"] != ""]
    for col in ["bike_id", "part_id"]:
        spread = assigned.groupby(col)["split"].nunique()
        n_spread = int((spread > 1).sum())
        if n_spread:
            problems.append(f"{n_spread} {col}s appear in more than one split")

    return problems


def make_run_dir(experiment: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RESULTS_DIR / f"{stamp}_{experiment}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(obj: Any, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
