# v3 plan: stronger pretrained backbones (written before any v3 run)

Goal: higher accuracy, chosen without any test set. This file is committed
before the first v3 result exists, so the selection rule cannot adapt to the
results.

## Fixed for every v3 run

- Data: the v2 development pool (train + val, 893 images). No split changes.
- Folds: the same 5 grouped folds as v2 (`src/cv.py`, seed 441).
- Score: out-of-fold macro-F1 on installed photos; for fine-tuning, the
  3-epoch moving average over stage-B epochs (as in v2).
- Neither the web test set nor `test_own` is opened, listed or scored.
- Backbones come from torchvision (no new packages), with their published
  ImageNet weights and each one's own eval preprocessing.

## Step 1: frozen-feature probe for every candidate backbone

Linear probe (Model 2 recipe, same C grid of 10 values) on: resnet18 (v2
reference), resnet50, convnext_tiny, efficientnet_v2_s (384 px), vit_b_16
(SWAG weights). This is cheap and measures how good each representation is.

## Step 2: fine-tune the two best new backbones

The two backbones other than resnet18 with the highest step-1 probe score
are fine-tuned with the v2 recipe (stage A 6 epochs, stage B up to 20
epochs, cosine schedule, RRC min scale 0.35, class-weighted loss, which won
the v2 ablation). Grid: stage-B learning rate {3e-5, 1e-4}, last block
unfrozen. Each configuration is scored with and without horizontal-flip
test-time augmentation (TTA), inside the same CV.

## Step 3: resolution

The backbone and learning rate that win step 2 are run once more at a
288 px crop (instead of 224), with the same grid otherwise.

## Selection rule

- **Model 3 (fine-tuned CNN), v3** = the single (backbone, configuration,
  epochs, TTA) with the highest smoothed installed CV macro-F1 among all
  fine-tuned candidates on these folds: the v2 runs and every v3 run. Ties
  go to the cheaper model (fewer parameters, then no TTA). If a v2 run wins,
  v3 changes nothing for Model 3.
- **Model 2 (linear probe), v3** = the probe on the same backbone as the
  selected Model 3, so Model 2 vs Model 3 still isolates fine-tuning (as
  the course plan requires).
- **Model 1 (HOG + SVM)** is unchanged from v2.

## Reporting

- v3 is reported as a clearly labeled extra experiment, next to v1 and v2.
- Picking the best of many candidates makes the winner's CV score
  slightly optimistic; only `test_own`, evaluated once, gives an unbiased
  number for the selected models.
- The CPU inference time of every selected model is reported, because the
  larger backbones are slower.
