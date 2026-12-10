# CycleScan

Classify the primary bicycle component in a close-up photo (CS 441 final project).
The rules for data, splits, and the frozen test set are in [CLAUDE.md](CLAUDE.md).

## Versions

| Tag | What it is | Selection | Test |
|---|---|---|---|
| `v1` | HOG + SVM, linear probe and fine-tuned ResNet-18 on the first data split (597 train / 125 val) | val split | Web test set (278 installed photos, 176 photographers), evaluated once: `results/20261206-011017_evaluate_test` |
| `v2` | Two more data rounds (+171 photos, train/val only), 5-fold grouped CV, imbalance ablation | grouped CV on train + val | Not scored on the web test set (already used); kept for `test_own` |
| `main` | v3: stronger torchvision backbones, rule fixed in [report/v3_plan.md](report/v3_plan.md) before any run. Selected: fine-tuned ConvNeXt-T (CV macro-F1 0.891) and the ConvNeXt-T probe (0.857) | grouped CV on train + val | `test_own` (own photos), once: [configs/evaluate_own.yaml](configs/evaluate_own.yaml) |

**Data:** images are not in this repository. `data/manifest.csv` lists every image with its
source URL, creator and license (Wikimedia Commons and Openverse/Flickr, openly licensed),
so `src/collect_web.py` can download them again. Trained weights (`*.pt`, `*.joblib`) are
not committed either; every run folder in `results/` has its config, metrics and predictions.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests                # should pass

# ImageNet weights for ResNet-18 download on first use. On python.org builds of
# Python on macOS, point SSL at certifi if the download fails with CERTIFICATE_VERIFY_FAILED:
SSL_CERT_FILE=$(python -m certifi) python -c "from src.cnn_transfer import pretrained_backbone; pretrained_backbone()"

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

## Milestone 2: models (tuned on validation only)

```bash
python -m src.baseline_hog_svm --config configs/hog_svm.yaml       # Model 1: HOG + SVM
python -m src.linear_probe     --config configs/linear_probe.yaml  # Model 2: frozen ResNet-18 + logistic regression
python -m src.cnn_transfer     --config configs/cnn_transfer.yaml  # Model 3: fine-tuned ResNet-18
```

Each run writes `results/<timestamp>_<experiment>/` with the config, grid search table,
saved model, `val_predictions.csv`, `val_metrics.json` (incl. installed-only subset and
part-level bootstrap CIs) and `summary.json`.

## Milestone 3: final test evaluation (once per model)

Put the three chosen run folders in `configs/evaluate.yaml`, then:

```bash
python -m src.evaluate --config configs/evaluate.yaml
python -m src.error_analysis --eval-dir results/<timestamp>_evaluate_test --sheets
```

`evaluate.py` is the only code that may load a test split. It records each (run, split)
pair in `results/test_registry.json` and refuses to evaluate the same pair twice.

## v2: more training data and cross-validated model selection

The web test set was used once (above), so improvements are chosen without it:

```bash
# 1. More train/val photos (rounds 4-5). Label sheets leave out test photographers unseen.
python -m src.collect_web --config configs/web_collect_round4.yaml --classes pedal brake_caliper brake_rotor cassette crankset
python tools/contact_sheets.py --out <dir> --skip-test-groups
# 2. Add the newly labeled photos to train/val only; no existing split (incl. test) changes
python -m src.split --config configs/split.yaml --append
# 3. 5-fold grouped CV over train+val (installed-only out-of-fold macro-F1), refit on train+val
python -m src.baseline_hog_svm --config configs/hog_svm_v2.yaml
python -m src.linear_probe     --config configs/linear_probe_v2.yaml
python -m src.cnn_transfer     --config configs/cnn_transfer_v2.yaml
```

The v2 models are evaluated once on `test_own` (your own photos):

```bash
python -m src.add_test_own --config configs/split.yaml     # freeze test_own (checks leaks + minimums)
python -m src.evaluate --config configs/evaluate_own.yaml
```

## Demo app

A Gradio page for live demos: upload or snap a photo of one bike part and it shows the
predicted component with a confidence bar for all 8 classes (it says "Not sure" under 50%).
It runs the selected v3 model (fine-tuned ConvNeXt-T) on CPU with the same preprocessing and
flip TTA as evaluation, needs no internet once installed, and only shows training photos as examples.

```bash
source .venv/bin/activate
python -m src.app          # opens http://127.0.0.1:7860
python -m src.app --lan    # also prints an address for a phone on the same Wi-Fi
```

Needs `results/20261206-175717_cnn_transfer_v3_convnext_tiny/model.pt` (not in git; use
`--run-dir` for another `cnn_transfer` run folder).

## Layout

```
configs/   one YAML per experiment
data/      raw/ (originals, never modified), manifest.csv, train/ val/ test/ (generated symlinks)
src/       common.py, build_manifest.py, collect_web.py, split.py, cv.py, dataset.py, the three model scripts, evaluate.py, metrics.py, error_analysis.py, make_report.py, add_test_own.py, app.py (demo)
tests/     unit tests
results/   one folder per run: config + metrics + figures
tools/claude-guard/   hook that keeps Claude out of the frozen test set (enabled via .claude/settings.json)
```
