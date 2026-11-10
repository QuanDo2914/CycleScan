"""Unit tests for Milestone 1 helpers. Run: python -m unittest discover tests"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd

from src.collect_web import license_allowed, parse_commons, parse_openverse
from src.split import UnionFind, assign_splits, build_groups, cross_split_duplicates, near_duplicate_pairs

ROOT = Path(__file__).resolve().parent.parent
GUARD = ROOT / "tools" / "claude-guard" / "guard_test_set.py"


def guard(tool: str, tool_input: dict) -> int:
    event = json.dumps({"tool_name": tool, "tool_input": tool_input})
    return subprocess.run([sys.executable, str(GUARD)], input=event, text=True, capture_output=True).returncode


class GuardTests(unittest.TestCase):
    def test_blocks_test_dir(self) -> None:
        self.assertEqual(guard("Read", {"file_path": f"{ROOT}/data/test/cassette/a.jpg"}), 2)
        self.assertEqual(guard("Bash", {"command": "ls data/test"}), 2)
        self.assertEqual(guard("Glob", {"pattern": "data/test/**/*.jpg"}), 2)

    def test_blocks_broad_listing(self) -> None:
        self.assertEqual(guard("Bash", {"command": "find data -name '*.jpg'"}), 2)
        self.assertEqual(guard("Bash", {"command": "ls -R data"}), 2)
        self.assertEqual(guard("Glob", {"pattern": "**/*.jpg"}), 2)
        self.assertEqual(guard("Glob", {"pattern": "data/**"}), 2)

    def test_allows_normal_work(self) -> None:
        self.assertEqual(guard("Read", {"file_path": f"{ROOT}/src/split.py"}), 0)
        self.assertEqual(guard("Glob", {"pattern": "**/*.py"}), 0)
        self.assertEqual(guard("Glob", {"pattern": "data/train/**/*.jpg"}), 0)
        self.assertEqual(guard("Bash", {"command": "ls data/val/pedal"}), 0)
        self.assertEqual(guard("Bash", {"command": "python -m src.evaluate --config configs/eval.yaml"}), 0)
        self.assertEqual(guard("Write", {"file_path": f"{ROOT}/src/evaluate.py", "content": "TEST = 'data/test'"}), 0)
        self.assertEqual(guard("Grep", {"pattern": "data/test", "path": "src"}), 0)

    def test_evaluate_exception_is_not_a_loophole(self) -> None:
        self.assertEqual(guard("Bash", {"command": "python -m src.evaluate; ls data/test"}), 2)


class LicenseTests(unittest.TestCase):
    def test_license_codes(self) -> None:
        allowed = ["cc0", "pdm", "by", "by-sa", "by-nc", "by-nc-sa"]
        for ok in ["CC BY-SA 4.0", "CC BY 2.0", "CC0", "Public domain", "CC BY-NC 2.0"]:
            self.assertTrue(license_allowed(ok, allowed), ok)
        for bad in ["CC BY-ND 4.0", "All rights reserved", ""]:
            self.assertFalse(license_allowed(bad, allowed), bad)

    def test_parse_commons(self) -> None:
        data = {"query": {"pages": {"1": {"pageid": 1, "imageinfo": [{
            "mime": "image/jpeg", "thumburl": "https://x/t.jpg", "url": "https://x/o.jpg",
            "descriptionurl": "https://commons.wikimedia.org/wiki/File:A.jpg",
            "extmetadata": {"LicenseShortName": {"value": "CC BY-SA 4.0"}, "Artist": {"value": "<a>Ann</a>"}}}]},
            "2": {"pageid": 2, "imageinfo": [{"mime": "image/svg+xml"}]}}}}
        imgs = parse_commons(data)
        self.assertEqual(len(imgs), 1)
        self.assertEqual(imgs[0].file_url, "https://x/t.jpg")
        self.assertEqual(imgs[0].creator, "Ann")

    def test_parse_openverse_skips_wikimedia(self) -> None:
        data = {"results": [
            {"id": "a", "url": "u", "foreign_landing_url": "l", "license": "by", "license_version": "2.0", "provider": "flickr", "filetype": "jpg"},
            {"id": "b", "url": "u", "foreign_landing_url": "l", "license": "by", "license_version": "2.0", "provider": "wikimedia"}]}
        imgs = parse_openverse(data, {"wikimedia"})
        self.assertEqual([i.image_id for i in imgs], ["a"])
        self.assertEqual(imgs[0].license, "CC BY 2.0")


class SplitTests(unittest.TestCase):
    def test_union_find(self) -> None:
        uf = UnionFind()
        uf.union("a", "b")
        uf.union("c", "b")
        self.assertEqual(uf.find("c"), uf.find("a"))

    def test_near_duplicates_merge_groups(self) -> None:
        h = imagehash.hex_to_hash
        hashes = {"x.jpg": h("ffffffff00000000"), "y.jpg": h("ffffffff00000001"), "z.jpg": h("0000000000000000")}
        pairs = near_duplicate_pairs(hashes, threshold=6)
        self.assertEqual([(a, b) for a, b, _ in pairs], [("x.jpg", "y.jpg")])
        df = pd.DataFrame({"image_path": ["x.jpg", "y.jpg", "z.jpg"], "bike_id": ["b1", "b2", "b3"]})
        groups = build_groups(df, pairs)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])

    def test_assign_splits_keeps_groups_together(self) -> None:
        rng = np.random.default_rng(0)
        classes = ["cassette", "pedal", "saddle"]
        rows = []
        for b in range(40):
            for k in range(3):
                rows.append({"image_path": f"{b}_{k}.jpg", "bike_id": f"web_{b}", "label": classes[(b + k) % 3]})
        rows += [{"image_path": f"t{k}.jpg", "bike_id": "own_t", "label": "pedal"} for k in range(5)]
        rows += [{"image_path": "amb.jpg", "bike_id": "own_t", "label": "ambiguous"}]
        df = pd.DataFrame(rows)
        split = assign_splits(df, df["bike_id"], ["own_t"], 0.2, seed=441)
        df["split"] = split
        self.assertTrue((df.loc[df["bike_id"] == "own_t", "split"].isin(["test", ""])).all())
        self.assertEqual(df.loc[df["label"] == "ambiguous", "split"].iloc[0], "")
        self.assertTrue((df[df["split"] != ""].groupby("bike_id")["split"].nunique() == 1).all())
        self.assertGreater((df["split"] == "val").sum(), 0)
        # Same seed, same result.
        self.assertTrue(split.equals(assign_splits(df, df["bike_id"], ["own_t"], 0.2, seed=441)))

    def test_cross_split_report(self) -> None:
        df = pd.DataFrame({"image_path": ["a", "b", "c"], "split": ["train", "val", "train"]})
        cross = cross_split_duplicates(df, [("a", "b", 2), ("a", "c", 1)])
        self.assertEqual(len(cross), 1)


if __name__ == "__main__":
    unittest.main()
