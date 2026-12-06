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

import tempfile

from src.build_manifest import scan_own_photos
from src.collect_web import WebImage, group_id, license_allowed, parse_commons, parse_openverse
from src.common import validate_manifest
from src.split import (
    UnionFind,
    assign_splits,
    build_groups,
    cap_isolated_in_train,
    cross_split_duplicates,
    near_duplicate_pairs,
    check_test_set,
)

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


class TAFeedbackTests(unittest.TestCase):
    def test_cap_isolated_in_train(self) -> None:
        # pedal train: 6 installed + 10 isolated -> at most 4 isolated may stay (6/10 = 60%).
        n = 20
        df = pd.DataFrame({
            "label": ["pedal"] * 16 + ["saddle"] * 4,
            "context": ["installed"] * 6 + ["isolated"] * 10 + ["installed"] * 4,
        })
        split = pd.Series(["train"] * 16 + ["val"] * 2 + ["train"] * 2)
        out = cap_isolated_in_train(df, split, 0.6, seed=1)
        pedal_train = (out == "train") & (df["label"] == "pedal")
        self.assertEqual(int((pedal_train & (df["context"] == "installed")).sum()), 6)
        self.assertEqual(int((pedal_train & (df["context"] == "isolated")).sum()), 4)
        self.assertTrue((out[16:] == split[16:]).all())  # val and compliant classes untouched
        self.assertEqual(len(out), n)

    def test_shared_part_merges_bikes(self) -> None:
        df = pd.DataFrame({
            "image_path": ["a", "b", "c"],
            "bike_id": ["own_b1", "own_b2", "own_b3"],
            "part_id": ["own_b1_pedal", "own_b1_pedal", "own_b3_saddle"],
        })
        g = build_groups(df, [])
        self.assertEqual(g[0], g[1])
        self.assertNotEqual(g[0], g[2])

    def test_isolated_only_groups_go_to_train(self) -> None:
        classes = ["cassette", "pedal", "saddle"]
        rows = []
        for b in range(30):
            ctx = "installed" if b < 20 else "isolated"
            for k in range(3):
                rows.append({"image_path": f"{b}_{k}", "bike_id": f"web_{b}", "label": classes[(b + k) % 3], "context": ctx})
        df = pd.DataFrame(rows)
        split = assign_splits(df, df["bike_id"], [], 0.2, seed=441)
        self.assertTrue((split[df["context"] == "isolated"] == "train").all())
        self.assertGreater((split == "val").sum(), 0)

    def test_check_test_set(self) -> None:
        rows = []
        for bike in range(5):
            for k in range(8):
                rows.append({"label": "pedal", "bike_id": f"own_t{bike}", "part_id": f"own_t{bike}_pedal", "context": "installed"})
        df = pd.DataFrame(rows)
        mins = {"bikes": 5, "images_per_class": 30, "parts_per_class": 3, "max_part_share": 0.34}
        report, fails = check_test_set(df, pd.Series(True, index=df.index), mins)
        self.assertEqual(report["per_class"]["pedal"]["parts"], 5)
        self.assertFalse(any("pedal" in f for f in fails))
        self.assertTrue(any("saddle" in f for f in fails))  # no saddle photos
        df.loc[:20, "part_id"] = "own_t0_pedal"  # one part dominates
        _, fails = check_test_set(df, pd.Series(True, index=df.index), mins)
        self.assertTrue(any("pedal: one part" in f for f in fails))

    def test_scan_own_photos_layout(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            own = root / "data/raw/own"
            for rel in ["bike3/s1/pedal/left/1.jpg", "bike3/s1/saddle/2.jpg", "bike3/s1/3.jpg"]:
                (own / rel).parent.mkdir(parents=True, exist_ok=True)
                (own / rel).write_bytes(b"x")
            rows = {r["image_path"].split("/")[-1]: r for r in scan_own_photos(own, root)}
            self.assertEqual(rows["1.jpg"]["part_id"], "own_bike3_pedal_left")
            self.assertEqual(rows["2.jpg"]["part_id"], "own_bike3_saddle")
            self.assertEqual(rows["3.jpg"]["label"], "")
            self.assertEqual(rows["1.jpg"]["context"], "installed")
            self.assertEqual(rows["1.jpg"]["session_id"], "own_bike3_s1")

    def test_web_group_is_photographer(self) -> None:
        a = WebImage("openverse", "1", "u", "l", "CC BY 2.0", "Jane Doe", ".jpg")
        b = WebImage("openverse", "2", "u", "l", "CC BY 2.0", "Jane Doe", ".jpg")
        c = WebImage("openverse", "3", "u", "l", "CC BY 2.0", "", ".jpg")
        self.assertEqual(group_id(a), "web_openverse_jane-doe")
        self.assertEqual(group_id(a), group_id(b))
        self.assertNotEqual(group_id(c), group_id(a))

    def test_validate_requires_context_and_part(self) -> None:
        df = pd.DataFrame([{
            "image_path": "x", "label": "pedal", "split": "", "bike_id": "b", "part_id": "",
            "session_id": "s", "context": "", "source": "own", "license": "own", "notes": ""}])
        problems = " ".join(validate_manifest(df, root=Path("/nonexistent")))
        self.assertIn("part_id", problems)
        self.assertIn("context", problems)


if __name__ == "__main__":
    unittest.main()


def test_cap_new_isolated_only_drops_new_rows() -> None:
    from src.split import cap_new_isolated

    # pedal train: 3 installed, 2 old isolated, 3 new isolated -> max isolated = 2, so all 3 new go
    ctx = ["installed"] * 3 + ["isolated"] * 5
    df = pd.DataFrame({"label": ["pedal"] * 8, "context": ctx})
    split = pd.Series(["train"] * 8)
    new = pd.Series([False] * 5 + [True] * 3)
    out = cap_new_isolated(df, split, new, 0.6, seed=0)
    assert (out[:5] == "train").all()
    assert (out[5:] == "").all()
