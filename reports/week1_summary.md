# Week 1 summary: Field protocol, data hygiene and EDA

Notebook: [`01_week1_eda`](../notebooks/week1_eda/01_week1_eda.ipynb) · Figures: [`figures/week1/`](figures/week1/)

## Brief requirements and where they are met

| Requirement | Where | Status |
|---|---|---|
| Class frequencies per animal | EDA §2, figure `01_images_per_cow` | ✅ |
| Image resolution distribution | EDA §4, figure `03_resolution` | ✅ |
| Field protocol: morning / afternoon light, smartphone capture | EDA §3, figure `02_capture_time`; [`docs/field_protocol.md`](../docs/field_protocol.md) | ✅ data analysis · ⏳ protocol write-up (TODO items) |
| 70 / 30 split strictly by `animal_id` | export notebook §7; `src/mpala_data.py` | ✅ |
| Zero ID overlap verified | export notebook §7 and EDA §9 (assertions) | ✅ |
| Custom PyTorch Dataset iterating over cattle folders | `src/mpala_data.py` (`MuzzleDataset`) | ✅ written · ⏳ demo cell |

## Dataset
- **4,994** images of **244** cows; **4,424** usable (cow ID + muzzle box); **570** not annotated (spread over 152 cows; no cow lost entirely; worst M21 with 75%).
- Two naming schemes: `cattle_…` (3,371 images, 122 cows, ID in the filename) and date-stamped (1,623 images, 122 cows, ID in the Roboflow tag).
- 313 photos were HEIC (converted to JPG by Roboflow).

## Class frequency
- Median **15** photos per cow, range **2–62**; the top 20% of cows hold 39% of images (Gini 0.30, moderate imbalance).
- Weighted Cross-Entropy weights for the train cows: **0.30–4.58** (the rarest cow weighs about 15× the most common).

![Images per cow](figures/week1/01_images_per_cow.png)

## Field conditions
- **423 morning, 438 afternoon, 0 midday** photos (861 with readable times), consistent with the early-morning / afternoon natural-light protocol.
- Field days: 7 Nov (34 cows) and 9 Nov (23 cows).

![Capture time](figures/week1/02_capture_time.png)

## Resolution and devices
- All images are high resolution (smallest short side 780 px).
- Most common: **6000 × 4000** (24 MP, 1,675 images, typical of a dedicated camera); **4032 × 3024 / 4080 × 3072** (12 MP smartphones); **1908 × 4032** (853 images, to be confirmed).

![Resolution](figures/week1/03_resolution.png)

## Muzzle boxes
- Median box short side **1,385 px**, covering about **21%** of the photo; only **4.1%** are below 300 px.

![Box geometry](figures/week1/05_box_geometry.png)

## Image quality (muzzle crops)
- Median sharpness 538; the blurriest 5% score below 42.
- 26 dark, 7 bright, **155 heavy-glare** (mostly pale muzzles in bright light), 41 low-contrast crops.
- Date-stamped crops are sharper than `cattle_` crops (median 708 vs 448).

![Quality](figures/week1/06_quality_distributions.png)

## Near-duplicates
- **317 images (7.2%)** have a near-identical burst twin of the same cow (216 pairs, 90 cows).

## Split hygiene
| Split | Cows | Images | Median photos per cow |
|---|---|---|---|
| Train | 170 | 3,116 | ~15 |
| Validation | 36 | 668 | ~15 |
| Test | 36 | 635 | ~15 |

**Zero cows in more than one split** (asserted in code). The splits are similar in photo counts, source mix and image quality.

![Split comparison](figures/week1/10_split_comparison.png)

## Implications for the next weeks
- Imbalance → Weighted Cross-Entropy + augmentation (Week 3).
- Mixed devices → CLAHE + sharpening (Week 2).
- Blur / overexposure → data-driven rejection thresholds.
- Near-duplicates → keep twins on the same side of gallery/query at evaluation.
- 570 missing boxes → annotate later, or recover them with the YOLO detector (Week 2 Step 2).
