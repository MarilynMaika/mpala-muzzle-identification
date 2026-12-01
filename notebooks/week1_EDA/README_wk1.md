# MPALA Week 1: Field Protocol, Data Hygiene and EDA

## 1. Objective

Week 1 turns the annotated field photos into a clean, documented dataset and studies it before any model is trained. It has two parts:

- **Export and split (`00_roboflow_export_and_split.ipynb`):** download the annotated photos from Roboflow, recover each photo's cow ID, audit the labels, and split the cows into train / validation / test so that **no cow appears in more than one split**.
- **Exploratory data analysis (`01_week1_eda.ipynb`):** class frequencies per cow, capture conditions, image resolution, annotation gaps, image quality, near-duplicate photos and a check that the splits are comparable.

### Brief requirements

| Week 1 requirement | Where | Status |
|---|---|---|
| Field protocol: capture constraints, smartphone photos in early-morning and afternoon light | EDA §3 (capture times), §4 (devices), §6 (quality); [`docs/field_protocol.md`](../../docs/field_protocol.md) | ✅ analysis · ⏳ protocol write-up has TODO items for the field team |
| Custom PyTorch Dataset that iterates over cattle folders | [`src/mpala_data.py`](../../src/mpala_data.py) (`MuzzleDataset`) | ✅ |
| 70% train / 30% held out, strictly by `animal_id` | Export notebook §6 | ✅ (70 / 15 / 15) |
| Verify zero images of a training cow in validation / test | Export notebook §6 and EDA §9 (assertions) | ✅ |
| Deliverable: EDA of class frequencies per animal and image resolution | EDA §2 and §4 | ✅ |
| Deliverable: data-splitter script guaranteeing zero ID overlap | Export notebook §6; `src/mpala_data.py` (`split_animals`, `verify_split`) | ✅ |

---

## 2. Files

```text
Roboflow: workspace mpala-cow-muzzle-dataset, project muzzle-annotation-0fzpo, dataset version 1
          (one class "muzzle"; Auto-Orient only, no resize, no augmentation)

MyDrive/MPALA/
└── mpala_week1_lite.zip            # made by the export notebook (Section 7), about 4.5 GB:
    ├── lite/crops/                 #   every muzzle crop at full original resolution
    ├── lite/thumbs/                #   a 1280 px preview of every photo
    ├── label_audit.csv             #   one row per photo: cow ID, size, box, issue flag, crop/preview paths
    └── splits.csv                  #   one row per cow: animal_id, split, n_images

Repository
├── notebooks/week0_export/00_roboflow_export_and_split.ipynb
├── notebooks/week1_eda/01_week1_eda.ipynb
├── notebooks/week1_eda/README.md             # this file
├── src/mpala_data.py                         # splitter, leakage check, PyTorch MuzzleDataset
├── data/                                     # splits.csv, label_audit.csv, missing_boxes.csv, eda_summary.json
├── docs/field_protocol.md                    # how the photos were taken
└── reports/figures/week1/                    # the 14 EDA figures
```

The EDA also writes `missing_boxes.csv`, `quality_metrics.csv`, `near_duplicates.csv` and `eda_summary.json`, and downloads them with the figures as `mpala_week1_eda_outputs.zip` (Section 11).

---

## 3. How to Run

Both notebooks run in Google Colab. **No GPU is needed.**

### Export and split: `00_roboflow_export_and_split.ipynb` (about 20–25 min)

1. Add your Roboflow key as a Colab secret named `ROBOFLOW_API_KEY` (key icon, notebook access on).
2. *Runtime → Run all.*

| Section | What it does | Time |
|---|---|---|
| 1. Setup | Libraries, Roboflow key, settings (`VERSION = 1`, `SEED = 42`) | < 1 min |
| 2. Check | Confirms the project and dataset version exist | < 1 min |
| 3. Download | Dataset version 1 in YOLO format, full resolution (about 5.5 GB) | 3–5 min |
| 4. Cow IDs | Name and tags of every photo from the Roboflow API | 1–2 min |
| 5. Label audit | Boxes to pixels, issue flags → `label_audit.csv` | 1–2 min |
| 6. Split | Animal-disjoint 70 / 15 / 15 split with leakage assertions → `splits.csv` | < 1 min |
| 7. Lite package | Crops + previews + CSVs → `mpala_week1_lite.zip` on Drive | 10–15 min |

### EDA: `01_week1_eda.ipynb` (about 10–15 min)

Needs `mpala_week1_lite.zip` on Drive. *Run all*; Section 0 copies and unzips the package. Section 6 (image quality) reads every crop and takes the longest.

---

## 4. Method

### 4.1 Recovering cow IDs

Roboflow exports lose the folder structure and rename every file (`cattle_003_3.JPG` → `cattle_003_3_JPG.rf.<code>.jpg`). The cow ID is recovered from the Roboflow API:
- **Tag first:** date-stamped photos such as `20261107_181144.jpg` carry the ID only as a tag (e.g. `M94`).
- **Filename second:** `cattle_<ID>_<n>` (e.g. `cattle_003_3.JPG` → cow `003`).

Each exported file is joined to its original name. Photos with no ID, or with conflicting IDs, would be flagged; none were found.

### 4.2 Label audit

YOLO boxes (fractions of the image size) are converted to pixels. Each photo is flagged as `ok`, `no_muzzle_box`, `multiple_muzzle_boxes` (the largest box is kept) or `no_cow_id`.

### 4.3 Animal-disjoint split

- **Unit of splitting:** whole cows, never single photos. Roboflow's own split is ignored, because it splits by photo and puts the same cow in train and test.
- **Ratios:** 70 / 15 / 15 of the cows, i.e. the brief's 70% train / 30% held out, with the held-out part shared equally between validation (tuning) and test (final score).
- **Stratified by photo count:** cows are ordered by number of photos, and validation and test cows are taken at evenly spaced positions, so every split gets both well- and sparsely-photographed cows. Seed 42, deterministic.
- **Minimum:** cows with fewer than 4 usable photos are excluded (too few to train on and to evaluate with gallery and query photos).
- **Leakage checks:** assertions stop the notebook if any cow appears in two splits. `src/mpala_data.py` repeats the check at image level.

### 4.4 PyTorch Dataset

[`src/mpala_data.py`](../../src/mpala_data.py) provides the custom loader the brief asks for:
- `MuzzleDataset(root, splits, split, transform, boxes_csv)` iterates over the cattle folders (`<root>/<animal_id>/*.jpg`) of one split and returns `(image, label)`, optionally cropping the muzzle box first.
- `split_animals(...)` is the standalone splitter, and `verify_split(...)` is the leakage check (animal and image level).
- `build_cow_folders(...)` rebuilds the one-folder-per-cow layout from `label_audit.csv`.

Week 3 uses its own `MuzzleROIDataset` over the same per-split, per-cow folder layout (`roi_300/<split>/<animal_id>/`) and repeats the zero-overlap check (`assert_split_hygiene`).

### 4.5 Lite data package

The full download (5.66 GB) did not fit on Google Drive, and the university blocks the OneDrive tool (rclone) needed to reach the larger OneDrive space. The lite package keeps every muzzle crop at **full resolution** plus 1280 px previews (4.5 GB). Quality scores measured on these crops matched those on the full photos closely in testing (brightness and contrast within 0.2%, sharpness within 0.5% on average).

---

## 5. Results

### 5.1 Export and split

- **4,994 photos of 244 cows**; all 4,994 matched to a cow (no photo without an ID, no conflicting IDs).
- **4,418** photos are fine. **570 have no muzzle box** likely due to them being null photos (blurry images or not other issues) (never annotated) and **6 have two boxes**.
- **Final split** (242 cows, 4,419 usable photos; 2 cows with fewer than 4 photos excluded):

| Split | Cows | Photos |
|---|---|---|
| Train | 170 (70%) | 3,116 (70.5%) |
| Validation | 36 (15%) | 668 (15.1%) |
| Test | 36 (15%) | 635 (14.4%) |

**PASS: zero cows appear in more than one split.**

### 5.2 EDA highlights

| Topic | Finding |
|---|---|
| Photos per cow | median **15**, range **2–62**; the top 20% of cows hold 39% of photos (Gini 0.30, moderate imbalance) |
| Weighted Cross-Entropy preview | weights **0.30–4.58** on the training cows (the rarest cow counts about 15× the most common) |
| Naming schemes | `cattle_…` 3,371 photos / 122 cows (ID in filename); date-stamped 1,623 photos / 122 cows (ID in tag) |
| File formats | 313 HEIC (iPhone) photos, converted to JPG by Roboflow |
| Capture light | **423 morning, 438 afternoon, 0 midday** (861 photos with a readable time) |
| Field days | 7 Nov 2026 (34 cows, 477 photos) and 9 Nov 2026 (23 cows, 384 photos) |
| Devices | **6000 × 4000** (24 MP, 1,675 photos, typical of a dedicated camera); 4032 × 3024 / 4080 × 3072 (12 MP phones); 1908 × 4032 (853 photos, to be confirmed) |
| Resolution | smallest short side 780 px, so every photo is far above the 300 px model input |
| Missing boxes | 570 photos across **152 cows**; no cow lost entirely; worst M21 (75%), L23 (56%), L27 (49%); 14.1% of `cattle_` photos vs 5.9% of date-stamped |
| Muzzle box size | median short side **1,385 px**, covering about 21% of the photo; only **4.1%** under 300 px |
| Sharpness | median 538 (Laplacian variance); blurriest 5% below 42; date-stamped crops sharper (708 vs 448) |
| Exposure | 26 dark, 7 bright, **155 with heavy glare** (mostly pale muzzles in bright light), 41 low-contrast crops of 4,424 |
| Near-duplicates | **317 photos (7.2%)** have a near-identical burst twin of the same cow (216 pairs, 90 cows) |
| Split comparison | the three splits match in photos per cow (median about 15), share of date-stamped photos (30–36%), sharpness and brightness |

![Photos per cow](../../reports/figures/week1/01_images_per_cow.png)

![Capture time](../../reports/figures/week1/02_capture_time.png)

![Resolution](../../reports/figures/week1/03_resolution.png)

![Within-cow variation](../../reports/figures/week1/09b_within_cow_variation.png)

![Split comparison](../../reports/figures/week1/10_split_comparison.png)

All 14 figures are in [`reports/figures/week1/`](../../reports/figures/week1/).

---

## 6. Key Findings

1. **The split is clean and fair.** 170 / 36 / 36 cows with zero overlap, and the image shares follow the cow shares to within 0.6 points. The test set measures recognition of **cows the models have never seen**.

2. **Imbalance is moderate**, not extreme (2–62 photos per cow, Gini 0.30). That motivates Weighted Cross-Entropy in Week 3, but the gain is expected to be small, and Week 3 confirmed this.

3. **The field protocol shows in the data.** Timed photos split evenly between morning and afternoon with none at midday, matching the plan to avoid harsh midday sun.

4. **Two kinds of device were used** (a 24 MP camera and 12 MP phones), with different sharpness. This motivates CLAHE contrast enhancement and sharpening in Week 2 to make images more uniform.

5. **Muzzles are photographed close up** (median box 1,385 px), so the 300 × 300 crops keep fine ridge detail. Only 4% need enlarging.

6. **570 photos (11%) were never annotated.** The gap is spread across many cows rather than losing any one. It is reported and listed in `missing_boxes.csv`; Week 2's detector later recovers 268 of them.

7. **Burst photos are common (7%).** Near-identical twins would make evaluation too easy if one were in the gallery and the other in the query set, so later evaluation keeps bursts together.

8. **Quality problems are a small minority:** blur (motion, focus), glare on pale muzzles and a few dark crops. The measured distributions set data-driven thresholds instead of guesses.

---

## 7. Limitations

- **Capture times are partial:** only 861 of 1,623 date-stamped photos have a readable time, and Roboflow removes EXIF metadata, so the `cattle_` photos have none.
- **Devices are inferred from image sizes.** Camera and phone models still need confirming with the field team (TODO in [`docs/field_protocol.md`](../../docs/field_protocol.md)).
- **570 photos are unannotated**, which leaves about 11% of the data unused for training.
- **Problems found later** (Week 4 data check): 7 crops are not muzzles (six paint ID marks and a strip of fur), and two cow tags are typos (`0656` for `066`, `MM105` for `M105`). They don't change the results, but they should be fixed in Roboflow before any re-export.
- **Lite package:** full photos are kept only as 1280 px previews; analyses that need full resolution use the full-resolution crops or the Roboflow download.

---

