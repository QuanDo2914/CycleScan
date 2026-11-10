# CycleScan

Classify the primary bicycle component in a close-up photo (CS 441 final project).
The rules for data, splits, and the frozen test set are in [CLAUDE.md](CLAUDE.md).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover tests     # should print OK

# Turn on the test-set guard for Claude Code (one time; Claude can't write .claude/ itself)
mkdir -p .claude && cp tools/claude-guard/settings.json .claude/settings.json
```

## Milestone 1 workflow: data, labels, splits

1. **Add your own photos** (never edit them afterwards):

   ```
   data/raw/own/<bike>/<session>/IMG_0001.jpg
   data/raw/own/<bike>/<session>/<label>/IMG_0002.jpg   # optional: sort by class
   ```

   `<bike>` is one physical bicycle, and `<session>` is one shoot (same place, day, and light).
   If you put photos in a subfolder named after a class or `ambiguous`, that folder is used as
   the label. Otherwise the label is left blank.

2. **Build the manifest:** `python -m src.build_manifest`
   This adds new photos to `data/manifest.csv`. Rows already in the manifest are never changed.

3. **Collect web images (for training and validation only):**
   `python -m src.collect_web --config configs/web_collect.yaml`
   The images come from Wikimedia Commons and Openverse, with the source URL and license recorded.
   The `label` column is left blank on purpose. The search term goes in `notes` only as a hint.
   Use `--classes pedal saddle` to collect some classes only, or `--dry-run` to count without downloading.

4. **Label:** fill in `label` in `data/manifest.csv` with one of the 8 classes or `ambiguous`.
   Rows left blank are excluded from all splits.

5. **Pick the test bikes:** set `test_bike_ids` in `configs/split.yaml`, for example
   `[own_bike1, own_bike2]`. A bike's id is `own_` followed by its folder name.

6. **Split and check for duplicates:** `python -m src.split --config configs/split.yaml`
   - Test: your test bikes. Train and val: everything else, about 80/20, grouped by `bike_id`.
   - Near-duplicate images (pHash, Hamming distance ≤ 6) are put in the same group first, so a
     copy of a photo cannot end up in both train and val. If a test image matches a train or val
     image, the script stops.
   - The script writes the `split` column, creates the `data/train|val|test/<class>/` symlinks,
     and saves a run summary in `results/<timestamp>_split/`.
   - Rerunning it needs `--force`, because changing splits is a deliberate decision.
   - `python -m src.split --check-only` re-checks the current splits for duplicates.

## Layout

```
configs/   one YAML per experiment
data/      raw/ (originals, never modified), manifest.csv, train/ val/ test/ (generated symlinks)
src/       common.py, build_manifest.py, collect_web.py, split.py (models arrive in Milestone 2)
tests/     unit tests
results/   one folder per run: config + metrics + figures
tools/claude-guard/   hook that keeps Claude out of the frozen test set (enabled via .claude/settings.json)
```
