#!/usr/bin/env python3
"""PreToolUse hook: keep Claude away from the frozen test set.

Blocks any tool call that reads, lists, or searches
  - data/test/
  - data/raw/own/<test bike>/   (bikes listed in configs/split.yaml test_bike_ids)
  - every image whose manifest row has split=test (web test images live in
    data/raw/web/ next to train/val images, so they are blocked by file name)
  - the whole data/ tree at once (recursive listings would reveal test files)
The one exception is a Bash command that runs src/evaluate.py, the only
code allowed to use the test set (final evaluation phase).

Enabled by .claude/settings.json (copy of tools/claude-guard/settings.json).
Standard library only, so it runs without the project venv.
Exit code 2 blocks the call and shows stderr to Claude.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALUATE_RE = re.compile(r"(src/evaluate\.py|-m\s+src\.evaluate)\b")
BROAD_LISTING_RE = re.compile(r"\b(find|tree|du|rsync|ls\s+(-\w*R\w*|--recursive))\b[^|;&]*\bdata\b(?!/(train|val|raw/web|manifest))")
PATH_KEYS = ("file_path", "notebook_path", "path", "pattern", "glob", "command", "url")
ALLOWED_DATA_SUBTREES = ("data/train", "data/val", "data/raw/web", "data/manifest.csv")


def test_bike_folders() -> list[str]:
    """Read test_bike_ids from configs/split.yaml without needing PyYAML."""
    cfg = ROOT / "configs" / "split.yaml"
    if not cfg.exists():
        return []
    text = cfg.read_text()
    ids: list[str] = []
    inline = re.search(r"^test_bike_ids:\s*\[(.*?)\]", text, re.M)
    if inline:
        ids = [s.strip().strip("'\"") for s in inline.group(1).split(",") if s.strip()]
    else:
        block = re.search(r"^test_bike_ids:\s*\n((?:\s+-\s*.+\n?)+)", text, re.M)
        if block:
            ids = [ln.split("-", 1)[1].strip().strip("'\"") for ln in block.group(1).splitlines() if "-" in ln]
    # bike_id "own_<folder>" lives at data/raw/own/<folder>/
    return [f"data/raw/own/{i[4:] if i.startswith('own_') else i}" for i in ids]


def manifest_test_files() -> set[str]:
    """File names of test-split images, read with the csv module (no pandas)."""
    import csv

    path = ROOT / "data" / "manifest.csv"
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {Path(r["image_path"]).name for r in csv.DictReader(f) if r.get("split", "").startswith("test")}


IMAGE_NAME_RE = re.compile(r"[\w.-]+\.(?:jpe?g|png|webp|heic|tiff?)", re.I)


def strings_in(obj: object) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in strings_in(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in strings_in(v)]
    return []


def normalize(text: str) -> str:
    return text.replace("\\", "/").replace(str(ROOT).replace("\\", "/") + "/", "")


def risky_search(base: str, pattern: str) -> bool:
    """True if a Glob/Grep could list files under data/ outside the allowed subtrees."""
    if base in ("", ".", str(ROOT)):
        base = ""
    target = f"{base}/{pattern}".strip("/")
    if any(target.startswith(a) for a in ALLOWED_DATA_SUBTREES):
        return False
    if target.startswith("data"):
        return True
    # A recursive pattern from the project root reaches data/ too, unless it
    # only matches code/text files.
    code_only = re.search(r"\.(py|ya?ml|md|json|txt|toml|ipynb|sh|cfg|ini)\}?$", pattern)
    return base == "" and pattern.startswith("**") and not code_only


def block(reason: str) -> None:
    print(f"Blocked by test-set guard: {reason}. The test set is frozen (see CLAUDE.md). "
          "If this task seems to need it, stop and ask Quan.", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    try:
        event = json.load(sys.stdin)
    except json.JSONDecodeError:
        return
    tool = event.get("tool_name", "")
    tool_input = event.get("tool_input", {}) or {}

    command = tool_input.get("command", "") if tool == "Bash" else ""
    if EVALUATE_RE.search(command) and not re.search(r"[;&|`$]", command):
        return  # running final evaluation (alone) is the one allowed use

    protected = ["data/test", "data/test_own"] + test_bike_folders()
    # Only path-like fields: writing code that *mentions* data/test is fine.
    keys = [k for k in PATH_KEYS if not (tool == "Grep" and k == "pattern")]  # Grep pattern is a regex, not a path
    texts = [normalize(s) for k in keys for s in strings_in(tool_input.get(k, ""))]
    for text in texts:
        for p in protected:
            if re.search(rf"(^|[\s'\"=/]){re.escape(p)}(/|\b|$)", text) or text.startswith(p):
                block(f"touches {p}")

    test_files = manifest_test_files()
    if test_files:
        for text in texts:
            if any(name in test_files for name in IMAGE_NAME_RE.findall(text)):
                block("touches a test-split image")

    if tool == "Bash" and BROAD_LISTING_RE.search(normalize(tool_input.get("command", ""))):
        block("recursive listing of data/ would include test images")

    if tool in ("Glob", "Grep"):
        base = normalize(tool_input.get("path", "") or "").strip("/")
        pattern = normalize((tool_input.get("pattern") if tool == "Glob" else tool_input.get("glob")) or "")
        if risky_search(base, pattern):
            block("broad search over data/ would include test images")


if __name__ == "__main__":
    main()
