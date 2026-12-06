"""Make numbered contact sheets of UNSPLIT, unlabeled images for labeling.

Only rows with an empty `split` are included, so no test image can ever
appear on a sheet. Each sheet is a grid of numbered thumbnails; an index CSV
maps (sheet, number) back to image_path.

Usage:
    python tools/contact_sheets.py --out <dir> [--per-sheet 20] [--tile 256]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.common import ROOT, load_manifest  # noqa: E402


def make_sheet(paths: list[str], tile: int, cols: int) -> Image.Image:
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=28)
    for i, p in enumerate(paths):
        with Image.open(ROOT / p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((tile - 4, tile - 4))
        x, y = (i % cols) * tile, (i // cols) * tile
        sheet.paste(im, (x + (tile - im.width) // 2, y + (tile - im.height) // 2))
        draw.rectangle([x, y, x + 44, y + 34], fill="yellow")
        draw.text((x + 4, y + 2), str(i), fill="black", font=font)
    return sheet


def drop_test_groups(df: pd.DataFrame, todo: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Remove rows tied to the frozen test set. Test images are hashed, never shown or listed."""
    from src.split import compute_phashes, near_duplicate_pairs

    test = df[df["split"] == "test"]
    same_photographer = todo["bike_id"].isin(set(test["bike_id"]))
    pairs = near_duplicate_pairs(compute_phashes(list(todo["image_path"]) + list(test["image_path"])), 6)
    test_paths = set(test["image_path"])
    near = {a if b in test_paths else b for a, b, _ in pairs if (a in test_paths) != (b in test_paths)}
    drop = same_photographer | todo["image_path"].isin(near)
    out.mkdir(parents=True, exist_ok=True)
    todo.loc[drop, ["image_path", "bike_id"]].to_csv(out / "skipped_test_groups.csv", index=False)
    print(f"skipped {int(drop.sum())} images tied to the test set ({int(same_photographer.sum())} same photographer, "
          f"{int((drop & ~same_photographer).sum())} near-duplicates)")
    return todo[~drop].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-sheet", type=int, default=20)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--skip-test-groups", action="store_true",
                    help="leave off images from test photographers or near-duplicates of test images "
                         "(they can never be used, and labeling them would mean looking at test-like images)")
    args = ap.parse_args()

    df = load_manifest()
    todo = df[(df["split"] == "") & (df["label"] == "")].reset_index(drop=True)
    if args.skip_test_groups:
        todo = drop_test_groups(df, todo, Path(args.out))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for s in range(0, len(todo), args.per_sheet):
        chunk = list(todo["image_path"][s : s + args.per_sheet])
        sheet_id = s // args.per_sheet
        make_sheet(chunk, args.tile, args.cols).save(out / f"sheet_{sheet_id:03d}.jpg", quality=85)
        for i, p in enumerate(chunk):
            index.append({"sheet": sheet_id, "num": i, "image_path": p})
    pd.DataFrame(index).to_csv(out / "index.csv", index=False)
    print(f"{len(todo)} images on {len(index) and index[-1]['sheet'] + 1} sheets in {out}")


if __name__ == "__main__":
    main()
