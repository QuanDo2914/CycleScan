# CS 441 Final Project: CycleScan, Recognizing Bicycle Components from Photos

*Report text in the order of the official template. Paste each section into the template and
insert the figures named in **[Figure: …]** at that spot (files in `report/figures/`). Every
number comes from a `results/` folder named next to it. Items in [brackets] are for Quan to fill in.*

**Group member names:** Quan Do
**NetIDs:** quando2

---

## Problem Description

**Motivation.** New riders often can't name the bicycle part they are looking at, so they can't
search for a repair guide, order the right replacement, or describe a problem to a shop.
CycleScan names the main component in a close-up photo, turning "the thing by the back wheel
that clicks" into "rear derailleur".

**Use case.** A beginner or casual cyclist is maintaining, repairing or upgrading a bike, or
checking a used bike before buying it. They point a phone at a part and get its name, a one-line
description, and how confident the model is. The same recognizer could tag photos in a bike-shop
intake form or a second-hand listing.

**Formalize the machine learning problem.** This is single-label, 8-way image classification. The
input is one RGB photo of a component installed on a bicycle, where neighboring parts may be
visible. The output is the primary component (the one that fills most of the frame, in focus,
roughly centered): cassette, rear derailleur, crankset, brake caliper, brake rotor, pedal, saddle
or handlebar, with a probability for each. The main metric is macro-F1 (classes are imbalanced),
with accuracy also reported.

## ML Approach

**Approach design.** **[Figure: model_ladder.png]** Two things make the task hard: parts vary
widely in appearance, and a close-up of one part usually shows a neighboring part too. With about
900 labeled images, training a CNN from scratch would overfit. So we compare hand-made features
against ImageNet transfer, as a ladder where each step changes exactly one thing. All three
models use the same images, splits and selection metric.

- **Model 1: HOG + SVM (baseline).** The image is converted to grayscale, center-cropped and
  resized to 128×128. We take a HOG descriptor (9 orientations, 2×2-cell blocks), standardize it,
  and classify it with scikit-learn `SVC`. The parts differ mostly in shape (teeth, arms, discs,
  pulleys), so edge histograms are a strong classical baseline that needs no pretraining. We tuned
  the cell size {8, 16}, linear C {0.001 to 1} and RBF C {1, 10, 100} × γ {0.3, 1, 3}: 26
  configurations.
- **Model 2: linear probe (middle point, from the TA's feedback).** An ImageNet CNN is frozen and
  used only as a feature extractor (resize, center crop, pooled penultimate features, extracted
  once and cached). We fit a multinomial L2 logistic regression on the standardized features. This
  measures what the pretrained representation gives on its own. We tuned C over 10 values from
  1e-4 to 3.
- **Model 3: fine-tuned CNN (proposed).** The same backbone and weights as Model 2. Stage A
  trains a new 8-way head on the frozen backbone. Stage B unfreezes the last stage at a lower
  learning rate. Augmentation is used on training images only. Adapting the features should help
  separate parts that appear together (a caliper and its rotor, a pedal and its crank). The table
  below separates what was tried from what the final model uses.

*Final model settings (fine-tuned ConvNeXt-T). Source: `configs/cnn_transfer_v3_convnext_tiny.yaml`,
`results/20261206-175717_cnn_transfer_v3_convnext_tiny/summary.json`.*

| Setting | Tried (round) | Selected for the final model |
|---|---|---|
| Backbone (ImageNet weights) | ResNet-18 (v1, v2); probes of ResNet-18/50, EfficientNetV2-S, ViT-B/16, ConvNeXt-T; fine-tuned ConvNeXt-T and EfficientNetV2-S (v3) | ConvNeXt-T, 224 px crop |
| Input resolution | 224, 288 px (v3) | 224 px |
| Stage A (frozen backbone, head only) | fixed in all rounds | 6 epochs, AdamW, lr 1e-3 |
| Stage B backbone learning rate | 1e-4, 3e-4 (v1, v2); 3e-5, 1e-4 (v3) | 1e-4 (head 1e-3), AdamW, weight decay 1e-4, cosine over 20 epochs |
| Stage B epochs | 1 to 20, chosen by smoothed CV (v2, v3); early stopping (v1) | 16 |
| Unfrozen blocks | last 1 or last 2 stages (v1, v2) | last stage only (`features.7`) |
| Augmentation | on / off (v1); random-resized-crop min scale 0.5 (v1) vs 0.35 (v2, v3) | random resized crop (min scale 0.35), horizontal flip, color jitter (0.3, 0.3, 0.3, 0.05) |
| Class-imbalance handling | balanced sampling vs class-weighted loss (v2); label smoothing 0 / 0.1 (v2) | class-weighted cross-entropy, no label smoothing |
| Test-time augmentation | none vs horizontal flip, scored inside CV (v3) | flip TTA (average of the two softmax outputs) |
| Batch size, seed | fixed | 32, seed 441 |

**Approach innovation.**

1. *A controlled three-model ladder.* Model 1 vs 2 isolates the value of pretrained features.
   Model 2 vs 3 (same backbone) isolates the value of adapting them to bikes. Each step is
   tested for significance.
2. *Backbone search with a selection rule fixed in advance.* Before any v3 run, we committed the
   candidates and the selection rule (`report/v3_plan.md`). We then probed five ImageNet backbones
   (ResNet-18/50, EfficientNetV2-S, ViT-B/16, ConvNeXt-T), fine-tuned the best two, and tried a
   higher resolution. Because the rule came first, the winner could not be picked after the fact.
   The selected fine-tuned ConvNeXt-T raised CV macro-F1 from 0.828 (ResNet-18) to 0.891.
3. *Training choices driven by errors.* Validation errors showed parts being cropped away and
   rare classes being missed. So we used a milder random-resized crop (min scale 0.35), compared
   a class-weighted loss with balanced sampling, scored TTA inside CV, and chose the epoch count
   by smoothed CV instead of noisy early stopping.
4. *An "I'm not sure" answer, chosen without test data.* The confidence threshold is chosen on
   CV predictions only (the lowest one with 95% accuracy on the photos it answers), then applied
   unchanged to our own test photos.
5. *A working app.* A Gradio app (`python -m src.app`, `--lan` for a phone) runs the final model
   offline and shows the part name, a description and the confidence for every class.

## Data

**Response to proposal feedback.** The TA made four suggestions, and each is implemented:
(1) *installed photos in training:* train is at least 60% installed per class, and model selection
uses installed photos only; (2) *a middle model:* the frozen-feature linear probe (Model 2);
(3) *a larger test set:* the web test has 30 to 50 images per class (278 total), plus 79 own
photos; (4) *instance-level splits:* splits are grouped by photographer, with pHash near-duplicate
merging and a duplicate check before training. Photographer grouping is a proxy for bike identity.
It keeps one person's photos of the same bike together, but it cannot guarantee complete instance
separation (two photographers could shoot the same bike).

**Data design.** **[Figure: data_overview.png]**

- *Sources.* For training and the first test set, we used openly licensed photos from Wikimedia
  Commons and Openverse (Flickr), found with our own queries and categories. No ML dataset was
  used and no retailer site was scraped. Source URL, creator and license are recorded per image.
  The second test set is our own phone photos.
- *Annotation.* Each candidate got one of the 8 classes, `ambiguous` (no single primary part) or
  off-topic, plus a context tag: `installed` (on a bike) or `isolated` (product shot). An AI
  assistant pre-labeled the candidates using the written rule and flagged 495 as `unsure`. I then
  checked labels by hand in a review page built for this (`tools/review_labels.py`): all 278 web
  test labels (99.3% agreed), all 79 own photos (100%), and all 359 `unsure` train/val photos
  (93.6% agreed). Of the 6,157 candidates, 1,281 have a clear primary part. 1,171 are used; 110
  isolated photos were held back to keep training mostly installed.
- *Leakage-safe splits (TA feedback).* One photographer's photos often show the same bike from
  several angles, so images are grouped by photographer. Groups that share a near-duplicate
  (perceptual hash, Hamming distance 6 or less) are merged, and each group goes to exactly one split.
  - **Web test set (frozen before any training):** whole groups, installed photos only, drawn at
    random until every class had 30 or more. That gives 278 images from 176 photographers, 30 to
    50 per class, with no photographer supplying more than a third of a class.
  - **Train/val:** the remaining groups, split with `StratifiedGroupKFold` (597/125), with train
    at least 60% installed per class. Two later collection rounds added 171 photos to train/val
    only, for 893 development images used in 5-fold grouped CV. 0 near-duplicate pairs exist
    across splits.
  - **Own test set (frozen after all models were final):** 79 phone photos of parts on bikes at
    a public rack and one at home, 8 to 11 per class. They were taken in two batches (67, then 12),
    and each batch was frozen and scored once. Bike identity wasn't recorded while shooting, so
    photos that might show the same bike were merged, giving 73 distinct parts. The code also
    rejects near-duplicates of any training image.

**Data innovation/effort.**

1. *Heavy curation.* Only 19% of 6,157 web candidates had a clear primary part. The
   primary-component rule, the `ambiguous` class and the installed/isolated tag make the labels
   match the real use.
2. *Instance-level leakage control.* Photographer grouping plus pHash merging, with a duplicate
   check before any training, as the TA asked.
3. *Training data matched to the test condition.* At least 60% installed per class, and model
   selection on installed photos only.
4. *Test sets protected by code.* Later data rounds were added append-only. New photos from a
   test photographer, or near-duplicates of a test image, were dropped using hashes only. A
   registry lets each model be scored once per test set, and the evaluation script refuses a
   second run.
5. *Two independent test sets:* new web photographers, and our own phone photos taken after
   the models were final.
6. *Measured label quality.* Every test label was checked by hand. The 23 training labels I would
   change (2.6% of development data) were left in place on purpose, because retraining after both
   test sets had been used would no longer leave those test results clean. Full provenance and a
   data card are in `docs/DATA.md`.

## Experiments & Analysis

**Experiments.**

*Metrics.* Accuracy, macro-F1, per-class F1 and confusion matrices. 95% CIs come from a bootstrap
that resamples whole photographer or part groups. Paired exact McNemar tests are Holm-corrected
over the pairs compared. All tuning and selection used validation or CV only.

*Results at a glance (accuracy, with macro-F1 in parentheses).*

| Evaluation | HOG + SVM | Linear probe | Fine-tuned CNN |
|---|---|---|---|
| Web test set, v1 models (ResNet-18), 278 photos | 0.353 (0.338) | 0.773 (0.774) | **0.802 (0.795)** |
| 5-fold CV, v3 models (ConvNeXt-T), 643 installed photos | 0.479 (0.411) | 0.871 (0.857) | **0.902 (0.891)** |
| Own photos, v3 models (ConvNeXt-T), 79 photos | 0.405 (0.378) | 0.924 (0.922) | **0.937 (0.935)** |
| Is the CNN significantly better than the probe? | | | web: no (p = 0.30); CV: **yes (p = 0.008)**; own: no (p = 1.0) |

Cells show accuracy, with macro-F1 in parentheses. The web test evaluates v1 ResNet-18 models.
Cross-validation and the own-photo test evaluate v3 ConvNeXt-T models. These evaluations use
different photo distributions, so their scores should not be interpreted as a direct improvement
from 80.2% to 93.7%. Sources: `results/20261206-011017_evaluate_test`,
`results/20261211-213011_cv_significance`, `results/20261212-062408_pooled_own`.
**[Figure: test_accuracy_macro_f1.png]**

*1. Web test set (v1).* Each model was selected on validation and then tested once.

| Model | Accuracy [95% CI] | Macro-F1 [95% CI] | Holm p vs HOG |
|---|---|---|---|
| HOG + SVM | 0.353 [0.293, 0.413] | 0.338 [0.278, 0.396] | |
| Linear probe (ResNet-18) | 0.773 [0.717, 0.827] | 0.774 [0.714, 0.824] | 2.0e-23 |
| Fine-tuned ResNet-18 | **0.802** [0.753, 0.848] | **0.795** [0.742, 0.841] | 1.5e-27 |

Validation choices: augmentation helped every fine-tuning setting (0.853 vs 0.793 val macro-F1),
unfreezing more blocks did not, and 16-px HOG cells beat 8-px cells. Per-class F1 of the CNN ranges
from 0.951 (cassette) to 0.553 (pedal). **[Figure: cnn_transfer_confusion_matrix_row_normalized.png]**

*2. Improvements chosen by grouped CV only (v2, v3).* The web test set was not reused, because its
errors had already been examined.
- More data (+171 photos, mostly pedals, calipers and rotors) and CV selection: fine-tuned
  ResNet-18 at 0.826 CV macro-F1. The ten fine-tuning configurations span only 0.807 to 0.828.
  Balanced sampling (0.825) and weighted loss (0.828) are tied, and label smoothing did not help.
- Backbone probe sweep: ResNet-18 0.758, ResNet-50 0.778, EfficientNetV2-S 0.820, ViT-B/16 0.820,
  ConvNeXt-T 0.857. Fine-tuned: ConvNeXt-T 0.891, EfficientNetV2-S 0.890, ConvNeXt-T at 288 px
  0.885. TTA changed scores by less than 0.01. **[Figure: v3_cv_candidates.png]**
- Paired McNemar on the 643 CV predictions (Holm over 4 tests): fine-tuned ConvNeXt-T beats its
  probe (36 vs 16 disagreements, p = 0.008) and beats fine-tuned ResNet-18 (68 vs 33, p = 0.001).
  Both beat HOG with p < 1e-56. These p-values are slightly optimistic, because configurations
  were chosen on the same folds.

*3. Own-photo test (v3 models, scored once).* The first batch alone (67 photos) gave fine-tuned
ConvNeXt-T 0.955 [0.899, 1.000], probe 0.925 and HOG 0.388. The 12-photo second batch gave the
CNN 10/12, the probe 11/12 and HOG 6/12. Pooled from the saved predictions (73 parts): CNN
0.937 [0.879, 0.987], probe 0.924 [0.862, 0.975], HOG 0.405 [0.293, 0.519]. Both pretrained
models beat HOG (Holm p < 1e-9), and the CNN and probe disagree on only 5 photos (p = 1.0).

*4. Answering only when confident (first own batch only, 67 photos; separate from the 79-photo
pooled result above).* **[Figure: selective_prediction.png]** On CV, a threshold of
0.66 answers 89% of photos at 95.1% accuracy (vs 90.2% when answering all). On the first batch of
own photos, it answered 64 of 67 at 95.3% (vs 95.5% for all). It set aside 3 correct photos and
kept all 3 errors, which were made with high confidence.

*5. Where the final model looks on its errors.* **[Figure: gradcam_own_errors.png]** Grad-CAM on
ConvNeXt-T's last stage (`tools/gradcam.py`), run on own photos after they were scored, so
it changes nothing. In 4 of the 5 errors the heat sits on a neighboring part:
the rotor next to a caliper, the saddle in a wide handlebar shot, the tire and fork behind a
pedal, and the cable of a rim brake. In the correct examples it sits on the labeled part.

**Conclusions.**

- **Pretrained features matter most.** Moving from HOG to pretrained features adds about 40 to 50
  points of accuracy on every evaluation, and every comparison is significant. HOG confuses
  shape-alike classes (saddle/handlebar, cassette/derailleur).
- **Fine-tuning helps, but by less.** It leads by 1 to 3 points everywhere. Fine-tuning improves
  the observed scores, with statistical support in CV (p = 0.008) but no significant advantage on
  either independent test set, where the models disagree on too few images (46 and 5).
- **The backbone matters more than hyperparameters.** Tuning ResNet-18 moved CV macro-F1 by about
  2 points, and switching to ConvNeXt-T added about 6 (p = 0.001).
- **The remaining errors are confident confusions between neighboring parts:** a caliper with its
  rotor, a pedal on its crank, a wide handlebar shot that includes the saddle. After additional data
  and model changes, pedal F1 increased from 0.553 on the web test to 0.875 in CV. This comparison
  does not isolate the effect of additional data. Grad-CAM suggests that attention to neighboring
  parts contributes to several errors (result 5), and because these errors are confident, a
  confidence threshold can't catch them (result 4). Locating the primary part first, with detection or cropping, is the natural next
  step.
- **Final model:** fine-tuned ConvNeXt-T, used in the app. I selected it because it had the
  highest selection score under the predefined CV rule (installed macro-F1 0.891) and the highest
  observed own-photo accuracy. Its advantage over the probe on the independent test sets remains
  uncertain. The probe is also faster: 434 vs 790 ms per image on CPU (batch 1, including image
  loading; the CNN's flip TTA doubles its forward passes), from
  `results/20261211-161615_evaluate_test_own`. For a phone app either is fast enough, so I kept
  the more accurate model, but the probe is a reasonable cheaper choice. The CNN's accuracy on our
  own phone photos was 0.937 [0.879, 0.987], above the 80% target from the proposal. The own-photo set is small,
  from one rack on one day, so its intervals are wide.

**Experimental Thoroughness and Innovation.**

1. *Two test sets, each used once per model,* enforced by a registry. After the web test, every
   improvement was chosen by grouped CV, and the final models were then tested on fresh photos.
2. *Statistics for grouped data:* group-level bootstrap CIs and paired McNemar with Holm, on
   test and CV predictions alike.
3. *A selection rule written down before the backbone search,* and versioned rounds (`v1`,
   `v2` git tags) so no decision used test results.
4. *Ablations on identical folds:* augmentation, unfrozen depth, learning rate, label smoothing,
   imbalance handling, five backbones, TTA and resolution.
5. *Honest negative results are reported:* fine-tuning isn't significant on either test set, and
   the confidence threshold doesn't catch the remaining errors.
7. *Error analysis beyond the confusion matrix:* Grad-CAM heatmaps suggest that attention to
   neighboring parts contributes to several of the final model's errors on own photos.
6. *Reproducibility:* seed 441, one YAML config per run, and every number traceable to a
   `results/` folder.

**Limitations.** All training data are web photos. The own-photo test set is small (79 photos,
8 to 11 per class) and comes from one rack on one day, with bike identity inferred. Labels are AI
pre-labels checked by one person. Every test label was checked, but not every training label.
brake_rotor has only 40 development images.

## Video

[Link to the video, publicly viewable (YouTube unlisted, or Google Drive "anyone with the link")]

## Acknowledgments / Attribution

- **Code (required):** https://github.com/QuanDo2914/CycleScan. The README has the commands for
  every result. Tags `v1` and `v2`; `main` has v3 and the app.
- **Data:** data card https://github.com/QuanDo2914/CycleScan/blob/main/docs/DATA.md; per-image
  source, creator and license in
  https://github.com/QuanDo2914/CycleScan/blob/main/data/manifest.csv. Images are not
  redistributed; `src/collect_web.py` downloads them again.
- **External citations and resources:**
  - Photographers on Wikimedia Commons and Flickr, credited per image in the manifest.
  - N. Dalal and B. Triggs, "Histograms of Oriented Gradients for Human Detection," CVPR 2005.
  - K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016.
  - Z. Liu et al., "A ConvNet for the 2020s," CVPR 2022.
  - M. Tan and Q. Le, "EfficientNetV2," ICML 2021; A. Dosovitskiy et al., "An Image is Worth
    16x16 Words," ICLR 2021.
  - Q. McNemar, Psychometrika 1947; S. Holm, Scand. J. Statistics 1979.
  - PyTorch/torchvision (ImageNet weights), scikit-learn, scikit-image, imagehash, Gradio.
  - CS 441 staff (TA Savya Khosla) for proposal feedback: installed training photos, the
    linear-probe middle model, test-set size and instance-level splits.
  - AI use: Claude (Anthropic) was used as a coding assistant for the data pipeline and
    experiments, to pre-label candidate images (which I then checked as described in Data), and
    to help draft report text, which I edited. The video and slides were made without AI.
    [Quan: edit so this matches exactly what you did.]

## Group member contributions

Quan Do worked alone and did all of the work: [problem choice, data collection and label review,
own test photos, experiments, analysis, report, video].
