# CycleScan: Bicycle Component Recognition

CS 441 (Applied Machine Learning, UIUC) final project. Due December 13, 2026.
One student. This is an ML experiment first and an application second.
Strong experimental design and reliable evaluation matter more than features.

## Goal

Classify the single primary bicycle component in a close-up photo of a
component installed on a bicycle. Other components may be visible in the
frame. No brands, models, or specs.

## Classes (provisional, may be merged or dropped)

cassette, rear_derailleur, crankset, brake_caliper, brake_rotor, pedal,
saddle, handlebar

Use these exact lowercase names everywhere (folders, CSVs, plots).
Do not add, rename, merge, or drop a class without asking me first.

## Labeling rule: what "primary component" means

The primary component is the one the photo is clearly about: it occupies the
largest share of the frame, is in focus, and is roughly centered.
If two components are equally prominent, or none is clearly primary, the
image is labeled `ambiguous` in the manifest and excluded from train, val,
and test. Never guess a label. I assign final labels; you may flag images
you think are mislabeled or ambiguous, but do not change labels yourself.

## Data rules

- Every image is listed in `data/manifest.csv` with columns:
  `image_path, label, split, bike_id, part_id, session_id, context, source, license, notes`
- `bike_id` identifies the physical bicycle. For web images it identifies
  the photographer (`web_<provider>_<creator>`), because one person's
  photos often show the same bike or part from several angles.
  `part_id` identifies the one physical component the photo is about
  (e.g. `own_bike3_pedal_left`, `own_bike3_rotor_front`). For web images
  `part_id` = `bike_id`.
  `session_id` identifies one photo session (same place, day, lighting).
  `context` is `installed` (part mounted on a bicycle) or `isolated`
  (part alone, plain background, product-style shot).
- Splits are grouped by physical instance, never random per image. All
  images sharing a `bike_id` go to the same split, so every photo of a
  given physical part stays together (same geometry and wear, so random
  splitting would leak near-duplicates and inflate validation accuracy).
  If a part moved between two bikes, those bikes are merged into one group.
  Use grouped splitting (e.g. sklearn `StratifiedGroupKFold`).

Installed photos in training (TA feedback)
- The test set is installed parts, so train and val must be mostly
  installed photos too. Target: at least 60% `installed` per class in
  train, and val drawn from installed photos wherever possible, so model
  selection reflects test conditions.
- Sources for installed photos: my own bikes that are not test bikes,
  friends' bikes, and bike shop or rack bikes (with permission), each with
  its own `bike_id`; plus web photos of parts on bicycles.
- `src/split.py` reports the installed share per class and split.
  Val metrics are also reported on the installed-only subset.
- Run a near-duplicate check (perceptual hash) across all splits before
  any training. Duplicates across splits are a bug and must be reported.
- Web images must have a recorded source URL and license. Prefer openly
  licensed sources (Wikimedia Commons, Openverse). Do not scrape retailer
  sites.
- Raw images in `data/raw/` are never modified. All resizing and
  preprocessing happens in code.

## Test set: frozen

- Changed Dec 6 (my decision, time constraint): the test set is a held-out
  set of openly licensed web photos of installed parts, not my own photos.
  All candidates are labeled blind to split first; then `src/split.py`
  picks whole photographer groups (`bike_id`) for test at random with a
  fixed seed, from installed photos only, before any model is trained.
  Its photographers never appear in train or val, and near-duplicates
  (pHash) of test images anywhere else stop the script.
- A second frozen test set, `test_own` (my own photos of my bikes), is
  added later with the same rules. It never changes train/val, and each
  final model is evaluated once on it by the same `src/evaluate.py`.
- Limitation for the report: test comes from the same web sources as
  train/val, so it measures generalization to new photographers and bikes,
  not to a different capture setup.
- Size (TA feedback): at least 30 images per class (240+ total), all
  `installed`. Diversity matters more than count: many distinct
  photographers per class, and no single photographer (`part_id`)
  supplies more than about a third of a class.
- `src/split.py` checks these minimums from manifest counts only (images
  and distinct bikes/parts per class), without opening any test image.
- `data/test/` is used exactly once per model, by `src/evaluate.py`, in the
  final evaluation phase. It is never used for training, tuning,
  hyperparameter search, early stopping, threshold choice, or model
  selection.
- Do not open, list, sample, or summarize test images during development.
  If a task seems to need the test set, stop and ask me.
- All tuning and model selection uses the validation split only.

## Models

Baseline (Model 1): HOG features + SVM
- scikit-image `hog`, scikit-learn `SVC` (try linear and RBF).
- Fixed grayscale resize (default 128x128). Standardize features.
- Grid search C, gamma, and HOG cell size on validation.

Middle point (Model 2): linear probe on frozen pretrained features (TA feedback)
- Same backbone and ImageNet weights as Model 3, used only as a fixed
  feature extractor: resize + center crop, ImageNet normalization, take
  the pooled penultimate-layer vector. No augmentation, no fine-tuning.
- Features are extracted once per image and cached in `results/`.
- Classifier: scikit-learn `LogisticRegression` (multinomial, L2) on
  standardized features. Grid search C on validation.
- This isolates what the pretrained representation alone gives, so the
  report can separate "better features" (Model 1 vs 2) from "adapting the
  features to bikes" (Model 2 vs 3).

Proposed (Model 3): fine-tuned pretrained CNN
- PyTorch + torchvision. Default MobileNetV3-Small or ResNet-18 with
  ImageNet weights (same backbone as Model 2).
- Stage A: frozen backbone, train the classifier head (warm start).
- Stage B: fine-tune the last blocks with a lower learning rate.
- Standard augmentation on train only (random resized crop, flip,
  color jitter). No augmentation on val or test.
- Early stopping and epoch choice use val only.

Fair comparison
- All three models use the identical manifest and splits.
- Each gets a comparable, documented tuning budget on validation.
- Report the exact configuration used for every reported number.

## Evaluation (src/evaluate.py)

Shared by all three models, so every metric is computed the same way:
- Accuracy and macro-averaged F1
- Per-class precision, recall, F1
- Confusion matrix (counts and row-normalized)
- Inference time per image (CPU, batch size 1, median over runs)
- Bootstrap 95% confidence intervals for accuracy and macro-F1,
  resampling by `part_id` (photos of one part are not independent)
- McNemar's test on paired test-set predictions for each pair of models
  (1 vs 2, 2 vs 3, 1 vs 3), with Holm correction for the three tests
- Save misclassified test images grouped by (true, predicted) pair for
  error analysis

## Reproducibility

- Fixed random seeds (Python, NumPy, PyTorch). Record them.
- Each experiment has a config file in `configs/`.
- Each run writes to `results/<timestamp>_<experiment>/` with the config,
  metrics JSON, predictions CSV, and figures.
- Every number in the report comes from a file in `results/`. Never type
  or estimate a result by hand. If a number is missing, run the script.

## Folder structure

```
cyclescan/
  CLAUDE.md
  .claude/settings.json   hooks, including the data/test guard
  configs/                one YAML per experiment
  data/
    raw/                  untouched originals
    manifest.csv
    train/ val/ test/     generated by src/split.py
  src/
    split.py              grouped splits + duplicate check
    dataset.py            loading and transforms
    baseline_hog_svm.py   Model 1
    linear_probe.py       Model 2 (frozen features + logistic regression)
    cnn_transfer.py       Model 3
    evaluate.py           shared metrics + statistics
    error_analysis.py
  notebooks/              exploration only, no reported results
  results/
  report/                 figures and tables for the report and video
```

## How to work with me

- For each milestone, propose a plan first and wait for my approval
  before writing code.
- One milestone per commit, with a clear commit message.
- Keep code simple and readable. Python 3, type hints where helpful,
  small functions, no unnecessary frameworks.
- Ask before installing new dependencies, changing splits, touching
  labels, or deleting anything in `data/` or `results/`.
- If something might cause data leakage, stop and tell me.

## Milestones

1. Data collection, labeling, manifest, grouped splits, duplicate check (by Nov 20)
2. HOG+SVM baseline, frozen-feature linear probe, and fine-tuned CNN,
   tuned on validation (by Nov 30)
3. Final test evaluation, statistics, error analysis (by Dec 6)
4. Report and 5 to 6 minute video (by Dec 13)

## Out of scope unless I ask

Web upload interface, multi-component detection, real-time camera
recognition, bounding boxes or segmentation, interactive component
selection. The project must succeed without any of these.
