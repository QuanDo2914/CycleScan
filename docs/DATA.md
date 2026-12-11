# CycleScan data card

**What it is.** 1,171 labeled photos of bicycle components, 8 classes (cassette, rear_derailleur,
crankset, brake_caliper, brake_rotor, pedal, saddle, handlebar), built for the CS 441 final project.
It is not taken from any ML dataset or benchmark: every photo was found with our own search terms
and Commons categories, then labeled and split by us.

**Where the data is.** [`data/manifest.csv`](../data/manifest.csv) lists every candidate image
(6,157 rows) with its label, split, grouping ids, context, source URL, creator and license.
The image files are not redistributed (licenses differ per photo); `python -m src.collect_web`
downloads them again from the recorded URLs.

| | |
|---|---|
| Sources | Wikimedia Commons and Openverse (Flickr). No retailer sites were scraped. |
| Licenses | CC BY, CC BY-SA, CC BY-NC(-SA) (2.0 to 4.0), CC0, public domain; recorded per image |
| Candidates screened | 6,157 (4,787 ambiguous or off-topic and 89 unlabeled, all excluded) |
| Labeled with a class | 1,281 |
| Used | 1,171: 731 train, 162 val, 278 test (110 isolated photos held out so train stays at least 60% installed) |
| Context | `installed` (on a bike) or `isolated` (product-style). Test: 100% installed. Train: at least 60% installed per class |
| Grouping | `bike_id` = photographer (`web_<provider>_<creator>`); pHash near-duplicates (Hamming distance 6 or less) merged into one group |
| Splits | Whole groups only. Test: 176 photographer groups, 30 to 50 images per class, frozen before training. Train/val: `StratifiedGroupKFold`, seed 441 |
| Leakage check | 0 near-duplicate pairs across splits (pHash) |

**Manifest columns.** `image_path, label, split, bike_id, part_id, session_id, context, source,
license, notes`. `notes` holds the search query, the creator, the file URL, how the label was made
(`label_src`), and an `unsure` flag for borderline images.

**Labeling rule.** The label is the primary component: the one that fills the largest share of the
frame, is in focus and is roughly centered. If two parts are equally prominent, or none is clearly
primary, the photo is `ambiguous` and excluded from every split.

**Known limitations.** One annotator. All photos are web photos (many bikes, brands and
photographers, but not phone photos taken by an end user). brake_rotor is the smallest class
(40 train+val images).
