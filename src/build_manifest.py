"""Add your own photos from data/raw/own/ to data/manifest.csv.

Expected layout (one folder per physical bike, one per photo session):

    data/raw/own/<bike>/<session>/<label>/<file>.jpg
    data/raw/own/<bike>/<session>/<label>/<part>/<file>.jpg   (bike has two of this part)
    data/raw/own/<bike>/<session>/<file>.jpg                  (label it later)

or, sorted by part first (one folder per class, one subfolder per bike):

    data/raw/own/<label>/<bike>/<file>.jpg                    (session_id = own_<bike>_s1)
    data/raw/own/<label>/<file>.jpg                           (bike unknown: see below)

When the bike is unknown, photos are grouped into bikes from the time they were taken
(EXIF DateTimeOriginal): all such photos are sorted by time and a new group starts after a
gap of more than BURST_GAP_MIN minutes, so a burst of shots at one bike stays together.
This errs on the side of merging (two bikes shot close together become one group, which only
makes confidence intervals wider, never narrower). Photos without a timestamp form one group.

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
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image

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


BURST_GAP_MIN = 3.0


def photo_time(path: Path) -> datetime | None:
    """EXIF DateTimeOriginal (or DateTime) of a photo, if it has one."""
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
        return datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S") if raw else None
    except Exception:  # noqa: BLE001 - unreadable or no EXIF: treated as unknown time
        return None


def time_groups(paths: list[Path], gap_min: float = BURST_GAP_MIN) -> dict[Path, str]:
    """Group photos into bursts by EXIF time; returns path -> group name (t01, t02, ..., or tnone)."""
    timed = sorted((t, p) for p in paths if (t := photo_time(p)) is not None)
    out = {p: "tnone" for p in paths}
    group, prev = 0, None
    for t, p in timed:
        if prev is None or (t - prev).total_seconds() > gap_min * 60:
            group += 1
        out[p] = f"t{group:02d}"
        prev = t
    return out


def scan_own_photos(own_dir: Path, root: Path = ROOT) -> list[dict[str, str]]:
    """Return one manifest row per image under own_dir."""
    rows: list[dict[str, str]] = []
    files = [p for p in sorted(own_dir.rglob("*")) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    heic = [p for p in files if p.suffix.lower() == ".heic"]
    if heic:
        print(f"WARNING: {len(heic)} .heic photos cannot be read by the models. Convert them to JPEG, e.g.\n"
              "  for f in data/raw/own/**/*.HEIC(N); do sips -s format jpeg \"$f\" --out \"${f%.*}.jpg\" && mkdir -p ~/heic_originals && mv \"$f\" ~/heic_originals/; done")
        files = [p for p in files if p not in heic]
    loose = [p for p in files if len(p.relative_to(own_dir).parts) == 2 and p.relative_to(own_dir).parts[0] in VALID_LABELS]
    burst = time_groups(loose)
    if loose:
        sizes = pd.Series(list(burst.values())).value_counts()
        print(f"{len(loose)} photos without a bike folder -> {len(sizes)} bike groups by time "
              f"(gap > {BURST_GAP_MIN:g} min; sizes {sorted(sizes.tolist(), reverse=True)})")
    for path in files:
        parts = path.relative_to(own_dir).parts
        if parts[0] in VALID_LABELS:  # part-first layout: <label>/<bike>/<file> or <label>/<file>
            if len(parts) == 2:
                parts = (burst[path], "s1", parts[0], parts[1])
            elif len(parts) == 3:
                parts = (parts[1], "s1", parts[0], parts[2])
            else:
                print(f"skipping file in part-first layout: {len(parts)} levels deep")
                continue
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
