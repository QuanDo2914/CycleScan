"""Add your own photos from data/raw/own/ to data/manifest.csv.

Expected layout (one folder per physical bike, one per photo session):

    data/raw/own/<bike>/<session>/<label>/<file>.jpg
    data/raw/own/<bike>/<session>/<label>/<part>/<file>.jpg   (bike has two of this part)
    data/raw/own/<bike>/<session>/<file>.jpg                  (label it later)

`<label>` is one of the 8 classes or `ambiguous`; it is used as the label for
NEW rows only. `<part>` names one physical component when a bike has more
than one of that class, e.g. `pedal/left/` and `pedal/right/`, or
`brake_rotor/front/` and `brake_rotor/rear/`.

    bike_id    = own_<bike>
    part_id    = own_<bike>_<label>[_<part>]   (blank until labeled)
    session_id = own_<bike>_<session>
    context    = installed (own photos are of parts on a bicycle; edit by hand
                 for any product-style shot)

Existing rows are never changed: labels and splits you already set are kept.

Web images are added by src/collect_web.py, not by this script.

Usage:
    python -m src.build_manifest            # add new files, report counts
    python -m src.build_manifest --dry-run  # report only, write nothing
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.common import (
    IMAGE_EXTENSIONS,
    MANIFEST_COLUMNS,
    RAW_DIR,
    ROOT,
    VALID_LABELS,
    load_manifest,
    save_manifest,
    validate_manifest,
)


def scan_own_photos(own_dir: Path, root: Path = ROOT) -> list[dict[str, str]]:
    """Return one manifest row per image under own_dir."""
    rows: list[dict[str, str]] = []
    for path in sorted(own_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        parts = path.relative_to(own_dir).parts
        if len(parts) < 3:
            print(f"skipping file outside <bike_id>/<session_id>/: {len(parts)} level(s) deep")
            continue
        bike_id, session_id = parts[0], parts[1]
        label_folder = parts[2] if len(parts) >= 4 else ""
        label = label_folder if label_folder in VALID_LABELS else ""
        part = parts[3] if len(parts) == 5 else ""
        if len(parts) > 5:
            print(f"skipping file nested too deep: {len(parts)} levels")
            continue
        part_id = f"own_{bike_id}_{label}" + (f"_{part}" if part else "") if label else ""
        rows.append(
            {
                "image_path": path.relative_to(root).as_posix(),
                "label": label,
                "split": "",
                "bike_id": f"own_{bike_id}",
                "part_id": part_id,
                "session_id": f"own_{bike_id}_{session_id}",
                "context": "installed",
                "source": "own",
                "license": "own",
                "notes": "",
            }
        )
    return rows


def merge_new_rows(manifest: pd.DataFrame, rows: list[dict[str, str]]) -> tuple[pd.DataFrame, int]:
    """Append rows whose image_path is not already in the manifest."""
    known = set(manifest["image_path"])
    new = [r for r in rows if r["image_path"] not in known]
    if not new:
        return manifest, 0
    merged = pd.concat([manifest, pd.DataFrame(new, columns=MANIFEST_COLUMNS)], ignore_index=True)
    return merged, len(new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest()
    rows = scan_own_photos(RAW_DIR / "own")
    merged, n_new = merge_new_rows(manifest, rows)

    # Counts only. Never print per-image paths here: some own photos are test images.
    print(f"own photos found: {len(rows)}, new rows: {n_new}, total manifest rows: {len(merged)}")
    print(f"rows still unlabeled: {(merged['label'] == '').sum()}")

    problems = validate_manifest(merged)
    for p in problems:
        print(f"WARNING: {p}")

    if args.dry_run:
        print("dry run: manifest not written")
        return
    save_manifest(merged)
    print("wrote data/manifest.csv")


if __name__ == "__main__":
    main()
