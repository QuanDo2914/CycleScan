# CycleScan data card

**What it is.** 1,250 labeled photos of bicycle components, 8 classes (cassette, rear_derailleur,
crankset, brake_caliper, brake_rotor, pedal, saddle, handlebar), built for the CS 441 final project:
1,171 openly licensed web photos (train, val and the web test set) plus 79 of my own phone photos
(a second test set). It is not taken from any ML dataset or benchmark: every web photo was found
with our own search terms and Commons categories, then labeled and split by us.

**Where the data is.** [`data/manifest.csv`](../data/manifest.csv) lists every candidate image
(6,236 rows: 6,157 web candidates and 79 own photos) with its label, split, grouping ids, context, source URL, creator and license.
The web image files are not redistributed (licenses differ per photo); `python -m src.collect_web`
downloads them again from the recorded URLs. The own photos are not published.

| | |
|---|---|
| Sources | Web: Wikimedia Commons and Openverse (Flickr). No retailer sites were scraped. Own: phone photos of parts installed on bikes at a public bike rack and one at home |
| Licenses | Web: CC BY, CC BY-SA, CC BY-NC(-SA) (2.0 to 4.0), CC0, public domain; recorded per image. Own photos: taken by me |
| Web candidates screened | 6,157 (4,787 ambiguous or off-topic and 89 unlabeled, all excluded) |
| Web photos labeled with a class | 1,281 |
| Used | 1,250: 731 train, 162 val, 278 web test (110 isolated web photos held out so train stays at least 60% installed), and 79 own test photos (67 in `test_own`, 12 in `test_own2`) |
| Context | `installed` (on a bike) or `isolated` (product-style). Both test sets: 100% installed. Train: at least 60% installed per class |
| Grouping | `bike_id` = photographer (`web_<provider>_<creator>`); pHash near-duplicates (Hamming distance 6 or less) merged into one group |
| Splits | Whole groups only. Web test: 176 photographer groups, 30 to 50 images per class, frozen before training. Train/val: `StratifiedGroupKFold`, seed 441. Own test: 79 photos, 8 to 11 per class, 73 distinct parts, taken in two batches after all models were final; each batch was frozen and scored once |
| Leakage check | 0 near-duplicate pairs across splits (pHash); own photos are also checked against every training image |

**Manifest columns.** `image_path, label, split, bike_id, part_id, session_id, context, source,
license, notes`. `notes` holds the search query, the creator, the file URL, how the label was made
(`label_src`), and an `unsure` flag for borderline images.

**Labeling rule.** The label is the primary component: the one that fills the largest share of the
frame, is in focus and is roughly centered. If two parts are equally prominent, or none is clearly
primary, the photo is `ambiguous` and excluded from every split.

**How the labels were made.** An AI assistant (Claude, Anthropic) pre-labeled every web candidate
using the written labeling rule; these rows have `label_src=claude_prelabel` in `notes`, and the ones
it found borderline also carry `unsure` (495 of the images used). I then checked labels by hand in a
review page (`tools/review_labels.py`); the results are in `data/label_review_*.csv`:

| Set | Checked by hand | Agreed with the stored label |
|---|---|---|
| Web test | all 278 | 276 (99.3%) |
| Own photos (sorted into part folders by me, no AI pre-label) | all 79 | 79 (100%) |
| Train/val flagged `unsure` | all 359 | 336 (93.6%) |

The 23 train/val labels I would change (2.6% of development data) were left in place on purpose,
because retraining after both test sets had been used would no longer leave those results clean.
Train/val labels that were not flagged `unsure` were not all checked by hand.

**Known limitations.** One human reviewer, checking AI pre-labels. Training data are web photos only;
the own-photo test set is small (79 photos, 8 to 11 per class) and comes mostly from one bike rack
on one day, with bike identity inferred from photo times. brake_rotor is the smallest class
(40 train+val images).
