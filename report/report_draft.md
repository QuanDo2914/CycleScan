> **Superseded.** This is an early working draft from Dec 6, kept for history. Its placeholders
> and "planned" items were completed in the final report: see [final_report.md](final_report.md).

# CycleScan: Recognizing Bicycle Components from Photos

Draft report text for the CS 441 final project. Paste it into the official report
template and edit it in your own words. Every number below is copied from
`report/results_tables.md`, which `src/make_report.py` builds from the files in `results/`.
If a run changes, rebuild that file and update the numbers here from it.

---

## 1. Application

**What it does.** CycleScan takes a close-up photo of a part mounted on a bicycle and
names the main component shown. There are eight classes: cassette, rear derailleur,
crankset, brake caliper, brake rotor, pedal, saddle and handlebar.

**Who would use it and why.** New riders, people buying a used bike, and people
asking for help on a forum or at a shop counter often cannot name the part they are
looking at. "The thing next to the back wheel that clicks" might be the rear
derailleur or the cassette. A recognizer gives them the correct name. With the name they
can look up repair guides, order replacement parts, or describe the problem accurately.
The same recognizer could tag photos in a bike-shop intake app or a second-hand
marketplace listing. The project covers the machine-learning part only. Brand and model
identification, multi-part detection and a user interface are out of scope.

## 2. Machine-learning component

**Problem.** The task is single-label, 8-way image classification. Input: one RGB photo
of a component installed on a bicycle. Other parts may be visible in the frame. Output:
the class of the primary component, meaning the one that fills most of the frame, is
in focus and is roughly centered.

**Data collection.** No ready-made ML dataset was used. We collected 4,411 openly
licensed photos from Wikimedia Commons and Openverse (Flickr) using our own search
terms and Commons categories. For each photo we recorded the source URL, the creator
and the license. The licenses are CC BY, CC BY-SA, CC BY-NC(-SA), CC0 and public
domain. We did not scrape retailer sites.

**Annotation.** Each photo was labeled with one of the 8 classes, `ambiguous` (two
parts equally prominent, or no clear primary part), or off-topic. Each photo was also
tagged `installed` (on a bike) or `isolated` (product-style shot). Only clearly labeled
photos are used: 1,000 images. Ambiguous and off-topic photos (3,301) are excluded from
every split.
*[Quan: describe your labeling and review process here. The labels started as assisted
pre-labels, and uncertain ones were flagged for your review.]*

**Grouping and splits (leakage control).** One photographer's images often show the same
bike or part from several angles. Splitting at random by image would therefore leak
near-duplicates between splits and inflate scores. So:

- Every image is grouped by photographer (`web_<provider>_<creator>`), and each group
  goes into exactly one split.
- Near-duplicate photos are found with a perceptual hash (pHash, Hamming distance ≤ 6).
  Groups containing near-duplicates of each other are merged before splitting.
- **Test set (designed by us, frozen before any training).** Whole photographer groups
  were drawn at random (seed 441), using installed photos only, until every class had
  at least 30 images. Within any class, no single photographer supplies more than about
  a third of the images. Result: 278 test images from 176 photographers, 30 to 50 per
  class. Test photographers never appear in train or val. The split script stops if any
  test image has a near-duplicate elsewhere; no such leak was found.
- **Train and val.** The remaining groups were split with `StratifiedGroupKFold`
  (about 80/20). The test set contains only installed photos, so train is required to
  be at least 60% installed for every class. To meet this, some isolated photos were
  held out of train (110 in total). Val is drawn from groups that have installed photos.
- Final sizes: 597 train, 125 val, 278 test. A final pHash check found 0 near-duplicate
  pairs across splits.

**Evaluation design.**

- All tuning, early stopping and model selection used the validation split only. The
  selection metric was macro-F1.
- Each model was evaluated **once** on the test set by one shared script, which records
  each evaluation in a registry and refuses to run a second time.
- Metrics: accuracy, macro-F1, per-class precision, recall and F1, and confusion
  matrices.
- 95% confidence intervals come from a bootstrap that resamples photographer groups
  rather than single images, because photos from one photographer are not independent.
- Inference time is measured on CPU with batch size 1 and one thread (median).
- Significance: exact McNemar tests on paired test predictions for every pair of
  models, with Holm correction across the three tests.

## 3. Models and design decisions

All three models use the same manifest, splits and selection metric. Each was given a
documented tuning budget on val.

| Model | Description | Tuning budget on val |
|---|---|---|
| **1. HOG + SVM (baseline)** | Grayscale, center square crop, 128×128. HOG features (9 orientations, 2×2 blocks), standardized, then an SVM. | 26 configs: cell size {8, 16} × linear C {0.001 … 1} and RBF C {1, 10, 100} × γ multiplier {0.3, 1, 3} |
| **2. Linear probe** | ResNet-18 with ImageNet weights, frozen. Resize 256, center crop 224, take the 512-d pooled features. Standardized, then multinomial logistic regression (L2). | 10 values of C, from 1e-4 to 3 |
| **3. Fine-tuned ResNet-18 (proposed)** | Same backbone and weights. Stage A trains only the new head on a frozen backbone (6 epochs). Stage B fine-tunes the last block(s) at a lower learning rate, with early stopping on val macro-F1 (patience 4, max 20 epochs). Augmentation on train only: random resized crop, horizontal flip, color jitter. | 8 configs: stage-B learning rate {1e-4, 3e-4} × unfrozen blocks {layer4, layer3+4} × augmentation {on, off} |

Model 2 is a middle point between the other two. Comparing Model 1 with Model 2 shows
the value of better features. Comparing Model 2 with Model 3 shows the value of adapting
those features to bicycles.

**Effect of the design choices (val macro-F1, from the `grid_search.csv` of each run):**

- **Augmentation** helped in every fine-tuning setting. For example, with lr 3e-4 and
  layer4 unfrozen, val macro-F1 was 0.853 with augmentation and 0.793 without.
- **Unfreezing more layers** (layer3 + layer4) did not help on this small training set.
- **HOG cell size:** 16 px cells were better than 8 px. The best HOG model used a
  linear kernel.

Selected configurations: HOG cell 16 with linear SVM (C = 0.01). Linear probe C = 0.003.
CNN with lr_b = 3e-4, layer4 unfrozen, augmentation on.

## 4. Results

### Validation (used for model selection)

| Model | Val accuracy | Val macro-F1 | Val macro-F1, installed photos only |
|---|---|---|---|
| HOG + SVM | 0.448 | 0.418 | 0.363 |
| Linear probe | 0.800 | 0.798 | 0.746 |
| Fine-tuned ResNet-18 | 0.864 | 0.853 | 0.814 |

### Test (278 installed photos, 176 photographers, evaluated once)

| Model | Accuracy [95% CI] | Macro-F1 [95% CI] | CPU ms/image |
|---|---|---|---|
| HOG + SVM | 0.353 [0.293, 0.413] | 0.338 [0.278, 0.396] | 4.17 |
| Linear probe | 0.773 [0.717, 0.827] | 0.774 [0.714, 0.824] | 18.74 |
| Fine-tuned ResNet-18 | **0.802** [0.753, 0.848] | **0.795** [0.742, 0.841] | 18.68 |

### Statistical significance (exact McNemar, Holm-corrected)

| Comparison | Holm-corrected p | Significant at α = 0.05 |
|---|---|---|
| HOG + SVM vs fine-tuned CNN | 1.46e-27 | yes |
| HOG + SVM vs linear probe | 1.95e-23 | yes |
| Linear probe vs fine-tuned CNN | 0.302 | no |

Both models built on pretrained features are far better than the HOG baseline. The
fine-tuned CNN has the highest accuracy and macro-F1, and its validation score was
clearly better than the probe's. On the test set, however, its advantage over the
linear probe is not statistically significant: the two models disagree on only 46
images (27 favor the CNN, 19 favor the probe). Our conclusion is that most of the gain
comes from the pretrained representation. Fine-tuning gives a smaller improvement that
this test set cannot confirm. We choose the fine-tuned CNN as the final model because
it is best on both val and test at the same inference cost. The linear probe is a
cheaper alternative that is nearly as accurate.

Per-class test F1 for the fine-tuned CNN ranges from 0.951 (cassette) to 0.553 (pedal).
Confusion matrices are in `report/figures/`.

### Error analysis

The CNN's most frequent test errors (true class labeled as predicted class) are:

- pedal labeled as crankset or handlebar
- handlebar labeled as saddle
- brake rotor labeled as brake caliper
- brake caliper labeled as rear derailleur

Looking at the misclassified images:

- *Neighboring parts.* A pedal is mounted on the crank arm, and a rotor sits inside the
  caliper. Close-ups of one part almost always show the other.
- *Wide shots.* Handlebar photos taken from behind the bike often include the saddle.
  Some of these are borderline cases for the "primary component" rule.
- *Weak pedal training data.* Pedal had the fewest installed training photos
  (40 installed out of 66 in train), and most web pedal photos are isolated product
  shots.

30 test images were wrong for all three models, and 12 of them are pedals. HOG + SVM
fails mostly on shape-similar classes, such as saddle vs. handlebar and cassette vs.
rear derailleur. This suggests that gradient histograms on a 128-px gray image capture
too little of the part's identity.

### Improving the models without touching the test set (v2)

The error analysis pointed at two weaknesses: too few installed pedal photos, and a
validation set too small to choose between configurations reliably. After the test
evaluation we ran a second, versioned round of experiments (v2) that addresses both.
**No v2 decision used the web test set**, and v2 scores on that set would not be a
fair estimate any more, because the error analysis above has already looked at it.
The improved models are therefore evaluated only on the separate `test_own` set.

- **More data.** Two more collection rounds from Wikimedia Commons and Openverse added
  171 labeled photos (134 to train, 37 to val), focused on pedals, brake calipers and
  rotors. New photos were added append-only: no existing image changed split, and any
  photo by a test-set photographer, or a near-duplicate of a test image, was dropped
  automatically, using only file hashes, never by looking at it. The development pool
  is now 893 images.
- **Selection by grouped 5-fold cross-validation.** Instead of the 162-image val split,
  each configuration is scored on out-of-fold predictions over all 893 development
  images. Folds are grouped by photographer (merged with pHash near-duplicates), so no
  group appears in two folds. The score is macro-F1 on installed photos only, to match
  the test condition. The chosen configuration is then retrained on all 893 images.
- **CNN training changes:** a milder random-resized-crop (minimum scale 0.35 of the
  image, so the part is rarely cropped away), the number of fine-tuning epochs chosen
  by CV (smoothed over 3 epochs) instead of early stopping, and two ways of handling
  class imbalance compared in the same CV: class-balanced sampling (each batch drawn
  with equal class probability) and a class-weighted loss.

| Model | Selected configuration | CV macro-F1, installed | CV accuracy, installed |
|---|---|---|---|
| HOG + SVM | RBF, cell 16, C = 1, γ multiplier 1 | 0.411 | 0.479 |
| Linear probe | C = 0.1 | 0.758 | 0.781 |
| Fine-tuned ResNet-18 | lr_b 1e-4, layer4, no label smoothing, class-weighted loss, 17 stage-B epochs | **0.827** | **0.849** |

The ranking is the same as in v1. Out-of-fold pedal F1 of the CNN is about 0.77, close to
the other classes. (CV and test scores are not directly comparable, so whether pedals
really improved is a question for `test_own`.)
The ten CNN configurations all score between 0.807 and 0.828 (smoothed), so the choice
of learning rate and unfrozen blocks matters little, and label smoothing (0.1) did not
help. Class-balanced sampling (best 0.825) and the class-weighted loss (best 0.828) are
also within noise of each other. Both used the identical folds, and the pre-set rule
picks the highest score, so the final v2 CNN uses the class-weighted loss. We conclude
that the way class imbalance is handled does not matter at this data size.
Full tables, including per-class out-of-fold F1, are in `report/results_tables.md`.
These are cross-validation scores on development data, not test scores.

### Stronger pretrained backbones (v3)

The gap between Model 2 and Model 3 showed that the pretrained representation does most
of the work, so the next lever was a better representation. Before any v3 run, we wrote
down and committed the candidates and the selection rule (`report/v3_plan.md`). Every
v3 run uses the same 893 development images and the same 5 grouped folds as v2, and no
test data. All backbones are torchvision models with published ImageNet weights, each
with its own standard preprocessing.

1. **Frozen-feature probe for five backbones** (the Model 2 recipe). CV macro-F1 on
   installed photos: ResNet-18 0.758, ResNet-50 0.778, EfficientNetV2-S 0.820,
   ViT-B/16 0.820 and ConvNeXt-T **0.857**. The frozen ConvNeXt-T features alone
   already beat the fine-tuned ResNet-18 of v2 (0.827).
2. **Fine-tuning the two best new backbones**, as the rule required: ConvNeXt-T and
   EfficientNetV2-S. They used the v2 recipe with a class-weighted loss, two stage-B
   learning rates and the last stage unfrozen. Each configuration was scored with and
   without test-time augmentation (TTA): the average of the predictions for the image
   and its mirror image. ConvNeXt-T reached **0.891** and EfficientNetV2-S 0.890.
   EfficientNetV2-S runs at 384 px and needed a batch size of 16 to fit in memory.
3. **Higher resolution.** The winning ConvNeXt-T configuration at a 288 px crop scored
   0.885, no better than 224 px.

By the rule, the v3 models are a **fine-tuned ConvNeXt-T** (learning rate 1e-4, last
stage unfrozen, 16 stage-B epochs, with TTA; CV macro-F1 0.891, CV accuracy 0.902 on
installed photos) and, as Model 2, a **logistic-regression probe on frozen ConvNeXt-T
features** (0.857). Model 1 stays the v2 HOG + SVM (0.411). Keeping Models 2 and 3 on
the same backbone preserves the original comparison: better features (1 vs 2) versus
adapting them to bicycles (2 vs 3). Fine-tuning still adds about 3 points of macro-F1
on top of the stronger features. Out-of-fold pedal F1 of the v3 CNN is 0.875.

The winner was picked from several candidates, so its CV score is slightly optimistic.
TTA changed scores by less than 0.01, so it is a minor part of the gain. The
unbiased numbers for the v3 models will come from the one-time `test_own`
evaluation, which also measures their CPU inference time (ConvNeXt-T is larger than
ResNet-18). All tables are in `report/results_tables.md`, and
`report/figures/v3_cv_candidates.png` plots every candidate.

### Limitations

- The test set comes from the same web sources as train and val, with different
  photographers. It therefore measures generalization to new photographers and bikes,
  not to a different way of taking photos. A second frozen test set, `test_own`, made
  from our own photos with the same rules, is planned to address this. It is also the
  only clean test for the improved (v2 and v3) models. *[Update when it has been evaluated.]*
- The v1 validation set is small (125 images; brake_rotor has only 5), so v1 model
  selection is noisy for some classes. v2 reduces this with grouped cross-validation
  over all 893 development images.
- The labels come from one annotator, and the "primary component" rule involves
  judgment in wide shots.

## 5. Acknowledgements, contributions, code and data

- **Code:** https://github.com/QuanDo2914/CycleScan (tags `v1` and `v2`; `main` has v3). It covers data collection,
  manifest, grouped splits, the three models, evaluation and report tables. The README
  lists the commands to reproduce each result.
- **Data:** 1,171 labeled, openly licensed photos in train, val and test from Wikimedia Commons and Openverse
  (Flickr). `data/manifest.csv` lists the source URL, creator and license for every image.
  Images are not redistributed in the repository; they can be downloaded again from the
  recorded URLs.
- **Acknowledgements:**
  - The photographers on Wikimedia Commons and Flickr, credited per image in the manifest.
  - PyTorch/torchvision (ImageNet-pretrained ResNet-18/50, ConvNeXt-T,
    EfficientNetV2-S, ViT-B/16 with SWAG weights), scikit-learn, scikit-image, imagehash.
  - The CS 441 course staff, for TA feedback on installed training photos, the
    linear-probe model and test-set size.
  - *[State your use of AI assistance as the course policy requires. For example, Claude
    was used for coding and data-pipeline help and for drafting report text.]*
- **Contributions:** *[Quan Do, sole member: …]*
