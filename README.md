# CycleScan 🚲

Take a close-up photo of a bike part and CycleScan tells you what it is.

I built this for my CS 441 (Applied Machine Learning) final project at UIUC. I wanted to know
how well a model trained only on photos from the web could recognize parts on a real bike. The
model knows 8 parts: **cassette, rear derailleur, crankset, brake caliper, brake rotor, pedal,
saddle and handlebar**.

![CycleScan demo app](docs/demo.png)

## Try it

You need Python 3.11. The trained model file isn't in git (it's about 110 MB), so the app runs on
a machine that has `results/20261206-175717_cnn_transfer_v3_convnext_tiny/model.pt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.app          # opens the app in your browser
python -m src.app --lan    # prints a link you can open on your phone (same Wi-Fi)
```

Drop in a photo, take one with your webcam or phone, or tap one of the examples. You get the
part's name, how confident the model is and a bar for every class. If it's below 50% it says
*Not sure* and shows the runner-up instead of pretending. Everything runs locally, so photos
never leave your computer.

A few tips: get close so one part fills most of the frame, and keep in mind that the model
always picks one of the 8 parts, even for a photo of your cat.

## How well does it work?

I compared three models, from simple to strong:

1. **HOG + SVM**: hand-made edge features. This is the classic computer vision baseline.
2. **Linear probe**: a pretrained CNN used as a frozen feature extractor, with logistic regression on top.
3. **Fine-tuned CNN**: the same pretrained network, with its last block retrained on bike parts.

On a held-out test set of 278 photos of parts installed on bikes, taken by photographers the
models never saw in training:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| HOG + SVM | 35% | 0.34 |
| Linear probe (ResNet-18) | 77% | 0.77 |
| Fine-tuned ResNet-18 | **80%** | **0.80** |

Pretrained features make a huge difference. The fine-tuned model beats the probe, but not by a
statistically significant margin (McNemar p = 0.30). Pedals and brake calipers were the hardest
classes. They're small and often hidden behind other parts.

After that test run I collected more training photos and tried stronger backbones
(ResNet-50, ConvNeXt-Tiny, EfficientNetV2-S, ViT-B/16), picking the winner with 5-fold
cross-validation so the test set stayed untouched. A fine-tuned **ConvNeXt-Tiny** came out on
top at 0.89 macro-F1 in cross-validation, and that's the model the app uses.

Its final score comes from a second test set: 79 photos I took of parts on real bikes, after all
models were final, scored once:

| Model (v3) | Accuracy [95% CI] | Macro-F1 |
|---|---|---|
| HOG + SVM | 40.5% [29.3, 51.9] | 0.38 |
| Linear probe (ConvNeXt-Tiny) | 92.4% [86.2, 97.5] | 0.92 |
| Fine-tuned ConvNeXt-Tiny | **93.7%** [87.9, 98.7] | **0.94** |

The fine-tuned model and the probe differ on only 5 photos, so that gap isn't significant
(p = 1.0). The set is small, so the intervals are wide.

The full write-up is the final report, [report/final_report.md](report/final_report.md). The
generated tables for the v1-v3 runs (confidence intervals, per-class scores, confusions) are in
[report/results_tables.md](report/results_tables.md), and the data card is
[docs/DATA.md](docs/DATA.md).

## Keeping the evaluation honest

A few rules I stuck to so the numbers mean something:

- **Grouped splits.** Photos of the same physical part or from the same photographer always stay
  on one side of a split. Without this, near-identical photos leak from train into test and
  inflate the scores.
- **Duplicate check.** Every image gets a perceptual hash, and near-duplicates are grouped together first.
- **Test once.** Each model is scored on a test set exactly once. `src/evaluate.py` keeps a
  registry and refuses to run the same model on the same test set twice.
- **Numbers come from files.** Every number in the report is generated from the run folders in `results/`.

## Data

The images aren't in this repo. `data/manifest.csv` lists all of them with their source URL,
creator and license (openly licensed photos from Wikimedia Commons and Openverse/Flickr), and
`src/collect_web.py` can download them again. My own bike photos live in `data/raw/own/` and are
only used for testing.

## Reproducing the experiments

<details>
<summary>Step-by-step commands</summary>

**1. Data and splits**

```bash
python -m src.build_manifest                                    # add your own photos to the manifest
python -m src.collect_web --config configs/web_collect.yaml     # download web photos (train/val only)
# label each row in data/manifest.csv with one of the 8 classes (or "ambiguous")
python -m src.split --config configs/split.yaml                 # grouped splits + duplicate check
```

Your own photos go in `data/raw/own/<bike>/<session>/` (optionally in a subfolder named after the class).
Raw images are never modified.

**2. Models (v1, tuned on the validation split)**

```bash
python -m src.baseline_hog_svm --config configs/hog_svm.yaml
python -m src.linear_probe     --config configs/linear_probe.yaml
python -m src.cnn_transfer     --config configs/cnn_transfer.yaml
```

**3. Test evaluation (once per model)**

```bash
python -m src.evaluate --config configs/evaluate.yaml
python -m src.error_analysis --eval-dir results/<timestamp>_evaluate_test --sheets
```

**4. v2/v3: more data and cross-validated model selection**

```bash
python -m src.split --config configs/split.yaml --append          # add new photos to train/val only
python -m src.cnn_transfer --config configs/cnn_transfer_v3_convnext_tiny.yaml
python -m src.linear_probe --config configs/linear_probe_v3_convnext_tiny.yaml
python -m src.cv_significance --config configs/cv_significance.yaml   # paired McNemar + group bootstrap on CV predictions
```

**5. Final test on my own photos**

```bash
python -m src.add_test_own --config configs/test_own.yaml
python -m src.evaluate --config configs/evaluate_own.yaml
python -m src.add_test_own --config configs/test_own2.yaml      # second batch, 12 photos
python -m src.evaluate --config configs/evaluate_own2.yaml
python -m src.pool_eval --eval-dirs results/<ts>_evaluate_test_own results/<ts>_evaluate_test_own2
```

Each run writes a folder `results/<timestamp>_<experiment>/` with its config, metrics and predictions.
Run the unit tests with `python -m pytest tests`.

On macOS with the python.org build of Python, if the ImageNet weights download fails with
`CERTIFICATE_VERIFY_FAILED`, prefix the command with `SSL_CERT_FILE=$(python -m certifi)`.

</details>

## What's where

```
src/       data pipeline, the three models, evaluation, report tables, and the demo app (app.py)
configs/   one YAML file per experiment
data/      manifest.csv (images themselves aren't committed)
results/   one folder per run: config, metrics, predictions, figures
report/    final report, results tables and figures
tests/     unit tests
tools/     helper scripts (contact sheets for labeling, sample predictions)
```
