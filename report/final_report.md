# CS 441 Final Project: CycleScan, Recognizing Bicycle Components from Photos

*Report text organized to match the official template, section by section. Paste each section
into the template. Every number is copied from `report/results_tables.md` or from a
`results/` folder named next to it. Items in [brackets] are for Quan to fill in.*

**Group member names:** Quan Do
**NetIDs:** quando2

---

## Problem Description

**Motivation.** New riders often can't name the bicycle part they are looking at, so they can't
search for a repair guide, order a replacement, or describe a problem to a shop. CycleScan
takes a close-up photo of a part on a bike and names the main component. That turns "the thing
by the back wheel that clicks" into "rear derailleur", which they can then search for.

**Use case.** The user is a beginner or casual cyclist who is maintaining, repairing or
upgrading a bike, or checking a used bike before buying it. They point a phone at the part and
get its name, plus a one-line explanation of what it does. The same recognizer could tag photos
in a bike-shop intake form or a second-hand marketplace listing.

**Formalize the machine learning problem.** This is single-label, 8-way image classification.
The input is one RGB photo of a component *installed on a bicycle*, where other parts may be
visible. The output is one of: cassette, rear derailleur, crankset, brake caliper, brake rotor,
pedal, saddle, handlebar. That is the primary component, meaning the one that fills most of the
frame, is in focus and is roughly centered. The models also output a confidence for every class.
The main metric is macro-F1 (classes are imbalanced), with accuracy reported as well.

## ML Approach

**Approach design.** The project compares three models of increasing capacity
(Figure: `report/figures/model_ladder.png`).

*Design rationale.* The task has two difficulties: parts vary widely in appearance, and a
close-up of one part usually shows a neighboring part too. With only about 900 labeled images,
training a CNN from scratch would overfit, so the sensible choices are hand-made features or
transfer from ImageNet. The three models form a ladder, so that each step changes one thing:
HOG + SVM tests whether shape alone is enough. The linear probe swaps in pretrained features and
keeps a linear classifier. The fine-tuned CNN then lets those features adapt to bicycles. Because
consecutive models differ in only one way, any gain can be attributed to that change.
 All three use
the same images, splits and selection metric (validation macro-F1).

- **Model 1, HOG + SVM (baseline).** Each image is converted to grayscale, center-cropped to a
  square and resized to 128×128. We then compute a Histogram of Oriented Gradients (9
  orientations, 2×2-cell blocks), standardize it, and classify it with an SVM. HOG captures
  local edge shape, and the parts differ mainly in shape (teeth, arms, discs, pulleys), so this
  is a strong classical baseline that needs no pretraining. It is trained with scikit-learn
  `SVC`. We tuned HOG cell size {8, 16}, linear-kernel C {0.001 to 1}, and RBF-kernel C
  {1, 10, 100} × γ multiplier {0.3, 1, 3}: 26 configurations in total.
- **Model 2, linear probe on frozen pretrained features (middle point, suggested by the TA).**
  An ImageNet-pretrained CNN is used only as a fixed feature extractor. We resize, center-crop,
  take the pooled penultimate-layer vector, standardize it, and fit a multinomial L2 logistic
  regression. Features are extracted once and cached. This measures what the pretrained
  representation gives on its own, with no adaptation to bikes. We tuned C over 10 values from
  1e-4 to 3.
- **Model 3, fine-tuned pretrained CNN (proposed).** This uses the same backbone and weights as
  Model 2. Stage A trains a new 8-way head on the frozen backbone for 6 epochs. Stage B then
  unfreezes the last block(s) and fine-tunes them at a lower learning rate. Augmentation is used
  on training images only (random resized crop, horizontal flip, color jitter). Fine-tuning lets
  the features adapt to bike parts, which matters when similar-looking parts (a caliper and its
  rotor, a pedal and its crank arm) appear together. We tuned the stage-B learning rate
  {1e-4, 3e-4}, the number of unfrozen blocks {last, last two}, augmentation on/off, and the
  number of epochs (early stopping in v1, chosen by cross-validation in v2/v3). Later rounds
  also tested the class-imbalance handling, the backbone, test-time flip averaging, and input
  resolution (see Experiments).

Selected configurations (v1): HOG cell 16, linear SVM, C = 0.01. Probe C = 0.003 on ResNet-18.
CNN: ResNet-18, stage-B lr 3e-4, last block unfrozen, augmentation on.

**Approach innovation.**

1. *A three-model design that separates two sources of gain.* Model 1 vs Model 2 measures the
   value of better features (hand-crafted vs pretrained). Model 2 vs Model 3 measures the value
   of adapting those features to bicycles. Both models share one backbone, so the comparison is
   controlled, and each step is tested for statistical significance.
2. *A backbone sweep with a selection rule fixed in advance (v3).* Before any v3 run, we committed
   the candidate list and the selection rule to the repository (`report/v3_plan.md`). We then
   probed five pretrained backbones (ResNet-18/50, EfficientNetV2-S, ViT-B/16, ConvNeXt-T),
   fine-tuned the two best, and tested higher resolution. Because the rule was written first, the
   winner could not be chosen after seeing the results. The selected fine-tuned ConvNeXt-T raises
   CV macro-F1 from 0.828 to 0.891.
3. *Training choices driven by errors seen on validation.* A milder random-resized-crop (min scale
   0.35) keeps the part in the frame. Class-weighted loss was compared with class-balanced
   sampling, horizontal-flip test-time augmentation was scored inside the CV, and the number of
   fine-tuning epochs was chosen by CV, smoothed over 3 epochs, rather than by noisy early
   stopping.
4. *An "I'm not sure" option, chosen without test data.* The app should say when it isn't
   sure rather than guess. We choose a confidence threshold on the CV predictions only: the lowest
   threshold that gives 95% accuracy on the photos it answers. We then apply that threshold,
   unchanged, to the own-photo test set (results in Experiments).
5. *A working application.* A Gradio app (`python -m src.app`, `--lan` for a phone on the same
   network) runs the selected model offline. It shows the predicted part, a one-line
   explanation, and the confidence for every class.

## Data

**Data design.**

- *Sources.* All images are openly licensed photos from Wikimedia Commons and Openverse (Flickr),
  found with our own search queries and Commons categories. No ML dataset was used, and no
  retailer site was scraped. For every image we recorded the source URL, creator and license.
- *Annotation.* Each candidate got one of the 8 class labels, or `ambiguous` (two parts equally
  prominent, or no clear primary part), or off-topic. It was also tagged `installed` (on a bike)
  or `isolated` (product-style shot). Of 6,157 candidates, 1,281 have a clear primary part. 1,171 of
  them are used; the other 110 are isolated photos held out to keep train mostly installed. All ambiguous and off-topic images are excluded from every split.
  Labels were made in two steps. First an AI assistant (Claude) pre-labeled every candidate
  using the written labeling rule, and flagged 495 borderline images as `unsure`. Then I reviewed
  the labels by hand in a review page built for this (`tools/review_labels.py`). I checked all
  278 test images and agreed with 276 (99.3%). The 2 disagreements were brake calipers that I
  judged to be rear derailleurs, and no installed/isolated tag changed. The review is saved in
  `data/label_review_test.csv`. Because the test set had already been scored once, the original
  labels and scores are kept. Those 2 images change test accuracy by at most 2/278 = 0.7 points.
  I also checked all 359 train/val images that the pre-labeling had marked `unsure`, as an audit
  (`data/label_review_unsure.csv`). I agreed with 336 (93.6%). I judged 22 to be `ambiguous`
  (mostly wide crankset and handlebar shots) and relabeled 1 crankset as a pedal. These 23 images
  (2.6% of the 893 development images) were left as they were in training, because retraining
  after both test sets had been used would make those test results no longer clean. So the
  training labels contain a small, measured amount of noise.
- *Overview figure:* `report/figures/data_overview.png` (curation funnel, and images per
  class by split and installed/isolated context).
- *Train/val/test.* One photographer's images often show the same bike or part from several
  angles, so a random per-image split would leak near-duplicates. We therefore group images by
  photographer and merge any groups that share a perceptual-hash near-duplicate (pHash,
  Hamming distance 6 or less). Each group goes into exactly one split.
  - **Test (designed by us, frozen before any training):** whole groups, installed photos only,
    drawn at random (seed 441) until every class had at least 30 images. No photographer
    supplies more than about a third of a class. The result is 278 images from 176
    photographers, 30 to 50 per class.
  - **Train/val:** the remaining groups, split with `StratifiedGroupKFold` (about 80/20). Test
    photos are all installed, so train must be at least 60% installed in every class, and val is
    drawn from groups that have installed photos. The final pHash check found 0 near-duplicate
    pairs across splits.
  - **v2/v3:** two more collection rounds added 171 photos to train/val only. Those 893
    development images were then used for 5-fold grouped cross-validation.
  - **Second test set, `test_own` (our own phone photos):** 67 photos of parts on parked bikes
    (a public bike rack, plus one bike at home), 5 to 11 per class, taken on Dec 11 after all
    models were final. Bike identity was not recorded while shooting, so photos were grouped into
    55 bikes by appearance (photos that might show the same bike were merged), which gives 63
    distinct physical parts. I confirmed all 67 labels by hand (no changes,
    `data/label_review_own.csv`). The set was frozen with `src/add_test_own.py`, which checks
    for near-duplicates of any training image, and each model was scored on it once.
  - **`test_own2`:** 12 more own photos taken that evening, after `test_own` had been scored, to
    strengthen the smallest classes (6 brake calipers, 4 of them rim brakes; 3 rotors; 3 pedals).
    They were labeled and checked the same way (no changes), frozen as a separate split, and
    scored once. Both sets are then pooled from their saved predictions (79 photos, 73 parts,
    8 to 11 per class), with nothing re-run.

| Class | Train (installed %) | Val | Test | Test photographers |
|---|---|---|---|---|
| cassette | 60 (60%) | 13 | 32 | 27 |
| rear_derailleur | 122 (66%) | 20 | 33 | 28 |
| crankset | 88 (60%) | 16 | 33 | 31 |
| brake_caliper | 68 (79%) | 15 | 37 | 24 |
| brake_rotor | 30 (60%) | 5 | 30 | 29 |
| pedal | 66 (61%) | 19 | 30 | 25 |
| saddle | 64 (67%) | 13 | 33 | 29 |
| handlebar | 99 (92%) | 24 | 50 | 38 |
| **total (v1)** | 597 | 125 | 278 | 176 |

**Data innovation/effort.**

1. *Hand-curated from 6,157 raw web photos.* Web searches for bike parts return mostly product
   shots, whole bikes, or photos with no single primary part. Only 19% of candidates passed our
   labeling rule. The primary-component rule, the `ambiguous` class and the installed/isolated tag
   make the labels consistent with how the app will be used.
2. *Leakage control at the physical-instance level (TA feedback).* Grouping by photographer is
   a proxy for "same bike or same part". On top of that, pHash near-duplicate merging catches the
   same photo re-uploaded by different accounts. Every split is grouped, and a duplicate check
   runs before any training.
3. *Matching the training data to the test condition (TA feedback).* Retailer-style isolated
   photos look nothing like installed parts, so train is at least 60% installed per class (110
   isolated photos were held out to meet this). Validation is also scored on installed photos only.
4. *A test set protected by the code.* New data rounds were added append-only, and any new photo
   from a test photographer, or a near-duplicate of a test image, was dropped automatically using
   file hashes only, without ever opening the test images. A registry in `results/test_registry.json`
   lets each model be scored on the test set once, and the evaluation script refuses a second run.
5. *Two independent test sets.* A web test set of new photographers, plus our own phone photos
   of bikes on a public rack, taken after the models were final. This matches the real use case.
6. *Full provenance.* Every image has its source URL, creator and license in the manifest, so the
   dataset can be rebuilt and attributed. The data card is in `docs/DATA.md`.

## Experiments & Analysis

**Experiments.**

*Metrics.* Accuracy, macro-F1, per-class precision/recall/F1, and confusion matrices. 95%
confidence intervals come from a bootstrap that resamples whole photographer groups (2,000
resamples), because photos from one group are not independent. Models are compared with exact
McNemar tests on paired predictions, Holm-corrected across the three pairwise tests. Inference
time is the CPU median over single images (batch size 1, one thread).

*Validation (v1 model selection).*

| Model | Val accuracy | Val macro-F1 | Val macro-F1, installed only |
|---|---|---|---|
| HOG + SVM | 0.448 | 0.418 | 0.363 |
| Linear probe (ResNet-18) | 0.800 | 0.798 | 0.746 |
| Fine-tuned ResNet-18 | 0.864 | 0.853 | 0.814 |

Design decisions on validation: augmentation helped in every fine-tuning setting (for example,
0.853 with it vs 0.793 without at lr 3e-4 with the last block unfrozen). Unfreezing more blocks
did not help on this data size. For HOG, 16-px cells beat 8-px cells.

*Final test (278 installed photos, 176 photographers, each model evaluated once).*

| Model | Accuracy [95% CI] | Macro-F1 [95% CI] | CPU ms/image |
|---|---|---|---|
| HOG + SVM | 0.353 [0.293, 0.413] | 0.338 [0.278, 0.396] | 4.17 |
| Linear probe (ResNet-18) | 0.773 [0.717, 0.827] | 0.774 [0.714, 0.824] | 18.74 |
| Fine-tuned ResNet-18 | **0.802** [0.753, 0.848] | **0.795** [0.742, 0.841] | 18.68 |

| Test comparison (exact McNemar) | A right / B right | Holm p | Significant |
|---|---|---|---|
| HOG + SVM vs fine-tuned CNN | 12 / 137 | 1.5e-27 | yes |
| HOG + SVM vs linear probe | 17 / 134 | 2.0e-23 | yes |
| Linear probe vs fine-tuned CNN | 19 / 27 | 0.30 | no |

Per-class test F1 for the fine-tuned CNN ranges from 0.951 (cassette) to 0.553 (pedal).
Figures: `report/figures/test_accuracy_macro_f1.png`, `test_per_class_f1.png`, and the
confusion matrices.

*Follow-up experiments on development data only (v2, v3).* The v1 test set was not reused for
these, because its errors had already been studied. They are scored by out-of-fold predictions in
5-fold grouped CV over 893 development images. The score is installed-photo macro-F1.

| Round | Model | CV macro-F1 [95% CI] | CV accuracy |
|---|---|---|---|
| v2 | Linear probe, ResNet-18 | 0.758 [0.722, 0.790] | 0.781 |
| v2 | Fine-tuned ResNet-18 | 0.826 [0.781, 0.859] | 0.848 |
| v3 | HOG + SVM (v2) | 0.411 [0.361, 0.461] | 0.479 |
| v3 | Linear probe, ConvNeXt-T | 0.857 [0.823, 0.887] | 0.871 |
| v3 | **Fine-tuned ConvNeXt-T** | **0.891** [0.861, 0.921] | **0.902** |

| CV comparison (exact McNemar, 643 installed images, Holm over 4 tests) | A right / B right | Holm p | Significant |
|---|---|---|---|
| HOG + SVM vs ConvNeXt-T probe | 20 / 272 | 3.5e-57 | yes |
| ConvNeXt-T probe vs fine-tuned ConvNeXt-T | 16 / 36 | 0.0078 | yes |
| HOG + SVM vs fine-tuned ConvNeXt-T | 12 / 284 | 4.9e-68 | yes |
| Fine-tuned ResNet-18 (v2) vs fine-tuned ConvNeXt-T (v3) | 33 / 68 | 0.0013 | yes |

(Source: `results/20261211-213011_cv_significance`. Each model's configuration was chosen on these
same folds, so these p-values are somewhat optimistic.)

Backbone probe sweep (CV macro-F1): ResNet-18 0.758, ResNet-50 0.778, EfficientNetV2-S 0.820,
ViT-B/16 0.820, ConvNeXt-T 0.857. Fine-tuned: ConvNeXt-T 0.891, EfficientNetV2-S 0.890,
ConvNeXt-T at 288 px 0.885. Imbalance handling: balanced sampling 0.825 vs weighted loss 0.828.
Figure: `report/figures/v3_cv_candidates.png`.

*Final test of the selected v3 models on our own photos (`test_own`, 67 images, 63 parts,
each model evaluated once; `results/20261211-161615_evaluate_test_own`).*

| Model | Accuracy [95% CI] | Macro-F1 [95% CI] | CPU ms/image* |
|---|---|---|---|
| HOG + SVM (v2) | 0.388 [0.271, 0.500] | 0.340 [0.208, 0.447] | 53.6 |
| Linear probe, ConvNeXt-T | 0.925 [0.857, 0.985] | 0.913 [0.790, 0.976] | 433.7 |
| **Fine-tuned ConvNeXt-T** | **0.955** [0.899, 1.000] | **0.941** [0.842, 1.000] | 789.8 |

| test_own comparison (exact McNemar) | A right / B right | Holm p | Significant |
|---|---|---|---|
| HOG + SVM vs ConvNeXt-T probe | 1 / 37 | 5.7e-10 | yes |
| HOG + SVM vs fine-tuned ConvNeXt-T | 1 / 39 | 2.2e-10 | yes |
| ConvNeXt-T probe vs fine-tuned ConvNeXt-T | 1 / 3 | 0.63 | no |

\*Median per image on CPU with one thread, including decoding the full-resolution (12 MP) phone
photo. The fine-tuned model runs two forward passes (flip TTA). These times are not comparable to
the v1 times, which were measured on smaller web images.

*Answering only when confident (selective prediction; `results/20261211-222751_selective`,
figure `report/figures/selective_prediction.png`).* On the CV predictions (643 installed photos),
the lowest threshold that reaches 95% accuracy on answered photos is a top-class probability of
0.66. It answers 89% of photos at 95.1% accuracy, compared with 90.2% when answering everything.
Applied unchanged to the own-photo set, it answers 64 of 67 (96%) at 95.3% accuracy. Here it did
not help: the 3 photos it set aside were correct, and the 3 errors were all made with high
confidence. With only 3 errors this is weak evidence, but it is consistent with the error
analysis. The remaining mistakes are confident confusions between neighboring parts (a caliper
next to its rotor, a handlebar next to a saddle), not uncertain guesses. So a confidence
threshold alone can't fix them, and locating the primary part (detection or cropping) is the
natural next step.

*Second batch and pooled own-photo result.* On the 12 `test_own2` photos the fine-tuned model got
10 right (one rim-brake caliper predicted as handlebar, one pedal as caliper), the probe 11 and
HOG + SVM 6. Pooled with `test_own` from the saved predictions (`results/20261212-062408_pooled_own`,
79 photos, 73 parts):

| Model | Accuracy [95% CI] | Macro-F1 [95% CI] |
|---|---|---|
| HOG + SVM (v2) | 0.405 [0.293, 0.519] | 0.378 [0.253, 0.483] |
| Linear probe, ConvNeXt-T | 0.924 [0.862, 0.975] | 0.922 [0.846, 0.972] |
| **Fine-tuned ConvNeXt-T** | **0.937** [0.879, 0.987] | **0.935** [0.874, 0.984] |

McNemar (Holm): HOG + SVM is worse than both pretrained models (p < 1e-9). The probe and the
fine-tuned model are not significantly different (2 vs 3 disagreements, p = 1.0).

The fine-tuned ConvNeXt-T got 64 of 67 `test_own` photos right. Its three errors: two brake calipers
(predicted as brake rotor and rear derailleur) and one wide handlebar shot (predicted as saddle).

**Conclusions.**

- **Pretrained features are the biggest factor.** Both pretrained models beat HOG + SVM by more than
  40 points on test (0.35 to 0.77 accuracy). This is highly significant (Holm p < 1e-22), and
  the same holds in CV. HOG confuses shape-similar parts (saddle vs handlebar, cassette vs rear
  derailleur).
- **Fine-tuning helps, by a smaller margin.** On test, the fine-tuned ResNet-18 is best (0.802
  accuracy, 0.795 macro-F1), but its lead over the probe is not significant (p = 0.30; the
  models disagree on only 46 images). With the larger CV evaluation (643 paired images), the
  fine-tuned ConvNeXt-T beats its own probe significantly (p = 0.008). On our own photos it is
  again ahead (0.955 vs 0.925 accuracy), but with only 4 disagreements that is not significant
  (p = 0.63). Fine-tuning gives a real gain of about 3 points that the two test sets are too
  small to confirm on their own.
- **A better backbone matters more than tuning.** The ten ResNet-18 fine-tuning configurations
  all fall within 0.807 to 0.828, and the imbalance method makes no difference. Switching to
  ConvNeXt-T adds about 6 points, which is significant.
- **Remaining errors come from neighboring parts.** Pedals sit on crank arms and rotors sit inside
  calipers, so close-ups show both. Wide handlebar shots include the saddle. Pedal is the weakest
  test class (F1 0.553, 12 of the 30 images that all three models got wrong). After more pedal data
  was added, pedal reached 0.875 out-of-fold F1 with v3.
- **Final approach.** We choose the fine-tuned CNN. The v1 model (ResNet-18) reached 0.802
  accuracy on the web test set. The final v3 model (ConvNeXt-T) reached 0.955 accuracy
  [0.899, 1.000] on our first own-photo set, and 0.937 [0.879, 0.987] on all 79 own photos,
  well above the 80% target from the proposal.
  This is the model the demo app runs. The two test sets differ (web photos vs. our own close-ups),
  so their scores should not be compared directly. The own-photo set is small, so its intervals
  are wide.

**Experimental Thoroughness and Innovation.**

1. *Two test sets, each usable only once.* After the web test set had been used, all later
   improvements were judged only by CV, and the final models were then tested once on fresh
   photos of our own.
   *A one-time registry:* Each model's test evaluation is written to a registry,
   and the evaluation script refuses a second run. All tuning, early stopping and model selection
   used validation or CV only.
2. *Statistics that account for grouped data.* Bootstrap CIs resample photographer groups, and
   models are compared with paired exact McNemar tests with Holm correction, on both the test set
   and the CV predictions.
3. *Validation that matches the test condition.* Selection used installed-only macro-F1, because
   the test set and the real use case are installed parts.
4. *Rounds versioned to avoid test-set overfitting.* After looking at test errors, v2 and v3
   improvements were selected by grouped CV only, and each round has its own git tag. v3's
   candidates and selection rule were committed before any v3 run.
5. *Ablations of each design choice.* Augmentation, unfrozen depth, learning rate, label
   smoothing, imbalance handling, five backbones, TTA, and input resolution, each run on identical
   folds so they can be compared directly.
6. *Reproducibility.* Fixed seed 441, one YAML config per experiment, and every number in this
   report traceable to a `results/` folder (config, metrics JSON, predictions CSV).

**Limitations.** Training data is web photos only. The own-photo test sets are small (79 images in
total, 8 to 11 per class). Its photos come from one bike rack on one day, and
bike identity was inferred from appearance, so its confidence intervals are wide and may still be
somewhat optimistic. brake_rotor has only 40
development images. The labels are AI pre-labels checked by one person: both test sets
were fully reviewed by hand, as were all 359 borderline train/val images (2.6% of development
images would be relabeled, mostly to `ambiguous`). The remaining train/val labels were not
individually reviewed. The
primary-component rule also involves judgment in wide shots.

## Video

[Link to the video, publicly viewable (YouTube unlisted, or Google Drive set to "anyone with the link")]

## Acknowledgments / Attribution

- **Code (required):** https://github.com/QuanDo2914/CycleScan. The README lists the commands that
  reproduce each result. Tags: `v1` (test-set results), `v2`; `main` has v3 and the app.
- **Data:** data card at https://github.com/QuanDo2914/CycleScan/blob/main/docs/DATA.md; per-image
  list with source URL, creator and license at
  https://github.com/QuanDo2914/CycleScan/blob/main/data/manifest.csv. Images are not
  redistributed; `src/collect_web.py` downloads them again.
- **External citations and resources:**
  - Photographers on Wikimedia Commons and Flickr, credited per image in the manifest.
  - N. Dalal and B. Triggs, "Histograms of Oriented Gradients for Human Detection," CVPR 2005.
  - K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016 (ResNet).
  - Z. Liu et al., "A ConvNet for the 2020s," CVPR 2022 (ConvNeXt).
  - M. Tan and Q. Le, "EfficientNetV2," ICML 2021; A. Dosovitskiy et al., "An Image is Worth
    16x16 Words," ICLR 2021 (ViT).
  - Q. McNemar, "Note on the sampling error of the difference between correlated proportions or
    percentages," Psychometrika 1947; S. Holm, "A simple sequentially rejective multiple test
    procedure," Scand. J. Statistics 1979.
  - PyTorch/torchvision (ImageNet weights), scikit-learn, scikit-image, imagehash, Gradio.
  - CS 441 course staff (TA Savya Khosla) for proposal feedback on installed training photos, the
    linear-probe middle model, test-set size, and instance-level splitting.
  - AI use: Claude (Anthropic) was used as a coding assistant for the data pipeline and
    experiments, to pre-label candidate images (I reviewed all 278 web-test labels, 99.3% agreed;
    all 67 own-photo labels; and all 359 borderline train/val labels, 93.6% agreed), and to help draft report text, which I edited. The video and slides were
    made without AI. [Quan: edit so this matches exactly what you did.]

## Group member contributions

Quan Do worked alone and did all of the work: [problem choice, data collection and labeling review,
experiments, analysis, report, video].
