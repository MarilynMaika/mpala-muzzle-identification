# MPALA Week 2: Preprocessing, YOLO ROI Detection and Model Development

## 1. Objective

Week 2 builds the image pipeline between a raw field photo and the recognition model:

- **Step 1: preprocessing (`02a_step1_preprocessing.ipynb`).** A reusable module that makes the muzzle's beads and ridges stand out: crop → resize to 300 × 300 → **CLAHE** with a clipping limit → **unsharp mask** sharpening. The settings are chosen with measurements, not by eye alone.
- **Step 2: YOLO ROI extraction (`02b_step2_yolo_roi.ipynb`).** A **YOLOv8** detector that finds the muzzle automatically, trained on training cows only and scored on unseen test cows. It turns every photo into a preprocessed **300 × 300 muzzle image (ROI)**, the input for all later models.
- **Model development: transfer-learning baselines.** ImageNet-pretrained ResNet50 classifiers. These were run in the Week 3 notebook as its baseline row (see Section 5.3).

### Brief requirements

| Week 2 requirement | Where | Status |
|---|---|---|
| CLAHE with a clipping limit + unsharp mask sharpening | Step 1; [`src/mpala_preprocess.py`](../../src/mpala_preprocess.py) | ✅ |
| YOLO model to detect muzzle boxes, crop automatically, resize to 300 × 300 | Step 2 | ✅ YOLOv8n |
| Transfer learning with ImageNet weights on **ResNet50** | Week 3 notebook, row 1 (baseline) | ✅ |
| Transfer learning on **VGG16_BN** | Week 3 notebook, Section 11 | ⬜ written but **not run** (commented out as optional) |
| Custom fully connected head, SGD or Adam, dynamic learning-rate decay | Week 3 (`ClassifierNet`, AdamW, warm-up + cosine decay) | ✅ |
| Deliverable: modular PyTorch preprocessing module | `src/mpala_preprocess.py` (`MuzzlePreprocess` torchvision transform) | ✅ |
| Deliverable: cropped YOLO ROI output samples | Step 2 §7; `reports/figures/week2_step2/` | ✅ |
| Deliverable: baseline loss / accuracy curves across 30–50 epochs | Week 3 `*_curves.png` | ⚠️ max 30 epochs with early stopping (best epoch 6, patience 8) |

---

## 2. Files

```text
MyDrive/MPALA/
├── mpala_week1_lite.zip              # INPUT (Week 1): muzzle crops, label_audit.csv, splits.csv
├── week2_step1_outputs.zip           # Step 1: mpala_preprocess.py, preprocess_config.json, figures
└── MPALA_week2/                      # Step 2
    ├── roi_300.zip                   #   4,671 preprocessed 300x300 ROIs in split/animal_id/ folders
    ├── roi_manifest.csv              #   one row per photo: detected box, confidence, IoU vs hand box
    ├── yolo_runs/muzzle_det/         #   YOLO training run: weights/best.pt, results.csv, plots
    └── week2_step2_figures/          #   figures + step2_summary.json

Repository
├── notebooks/week2_preprocessing_detection/
│   ├── 02a_step1_preprocessing.ipynb
│   ├── 02b_step2_yolo_roi.ipynb
│   └── README.md                     # this file
├── src/mpala_preprocess.py           # the preprocessing module
└── reports/figures/week2_step1/, week2_step2/
```

**Why Week 2 is split into notebooks:** the full pipeline takes about 1.5–2 hours on Colab, which often disconnects long sessions. Each notebook is a self-contained stage that saves to Google Drive, so a disconnect only affects one stage, and the next stage reads the saved outputs. The stages also need different resources: Step 1 needs no GPU, and Step 2 needs a GPU and the Roboflow data.

---

## 3. How to Run

Run **Step 1 before Step 2**, since Step 2 loads Step 1's module and settings. Both notebooks look for their inputs in `MyDrive/MPALA/` (or `MyDrive/`).

### Step 1: `02a_step1_preprocessing.ipynb` (no GPU, about 10–15 min)

| Section | What it does |
|---|---|
| 1. Load data | Copies and unzips `mpala_week1_lite.zip` |
| 2. Module | Writes `mpala_preprocess.py` |
| 3. Steps | Each processing step on five real muzzles, plus close-ups |
| 4. Settings | 5 CLAHE clip limits × 4 sharpening strengths, by eye and measured on 150 training crops |
| 5. Sharpening | Unsharp mask vs the paper's 3 × 3 kernel |
| 6. Letterbox | Letterbox vs stretching |
| 7. PyTorch | The module inside a torchvision pipeline → tensor `(8, 3, 300, 300)` |
| 8. Save | `week2_step1_outputs.zip` to Drive |

### Step 2: `02b_step2_yolo_roi.ipynb` (T4 GPU, about 1.5 hours)

Needs the Colab secret `ROBOFLOW_API_KEY`. If Colab disconnects, *Run all* again: training resumes from the last saved epoch, and finished YOLO copies are skipped.

| Section | What it does | Time |
|---|---|---|
| 1. Setup | GPU, libraries, Week 1 tables, Step 1 module | 1 min |
| 2. Download | Full-resolution photos from Roboflow (5.5 GB), matched to the Week 1 table | 3–5 min |
| 3. YOLO dataset | 1280 px copies, same cow split as Week 1 | 5–10 min |
| 4. Train | YOLOv8n, COCO-pretrained, up to 50 epochs, early stopping | ~53 min |
| 5. Test | mAP, precision, recall and IoU on unseen test cows | 2 min |
| 6. ROI | Detect → crop at full resolution → preprocess → 300 × 300, for every photo | 15–25 min |
| 7. Samples | ROI output figures | 1 min |
| 8. Save | `roi_300.zip`, manifest, weights, figures to Drive | 2 min |

---

## 4. Method

### 4.1 Preprocessing module (Step 1)

```
crop muzzle (+10% margin) → letterbox to 300 × 300 → CLAHE on the L channel (clip 2.0, 8 × 8 tiles) → unsharp mask (σ = 1.5 px, amount 1.0)
```

- **Resize before enhancing:** CLAHE tiles and the sharpening radius then act at the same scale for every muzzle, whether it was 300 px or 3,000 px wide in the photo.
- **Letterbox, not stretch:** the crop is scaled evenly and padded with black, so bead shape and spacing are not distorted.
- **CLAHE on lightness only** (the L channel of the LAB colour space), so colours are not shifted.
- **Measurements:** local contrast (mean local standard deviation), noise (median absolute high-pass residual) and clipped pixels (pushed to pure black or white). They are taken on the muzzle area only, excluding the black padding.
- **Three ways to use it:** `preprocess(img, box)` on one image, `MuzzlePreprocess` as a torchvision transform, or `python src/mpala_preprocess.py --src … --dst …` on a folder.

### 4.2 YOLO detector and ROI extraction (Step 2)

- **Data:** only the 4,419 photos **with a hand-drawn box** train and test the detector. Unannotated photos still contain muzzles, so using them as empty images would teach the detector to miss muzzles. The split is the Week 1 split: 3,116 / 668 / 635 photos from 170 / 36 / 36 cows. **PASS:** no test cow was used for training.
- **Model:** YOLOv8n (3.0 M parameters), COCO-pretrained (transfer learning: 349 of 355 weight tensors kept), fine-tuned for one class `muzzle` at 640 px. AdamW (lr 0.002, chosen by Ultralytics), up to 50 epochs, early stopping after 15 epochs without improvement, best epoch kept.
- **ROI extraction:** YOLO runs on a 1280 px copy, the box is scaled back to the **full-resolution** photo, and the muzzle is cropped there with a 10% margin and passed through the Step 1 module. **Every** photo uses the detector's box, including training photos, so training and test crops are made the same way.

---

## 5. Results

### 5.1 Step 1: preprocessing

Sharpness rises at every step, e.g. cow 053: **460 → 1,473 (CLAHE) → 5,476 (unsharp mask)**. The bead and ridge pattern becomes much clearer.

| Setting (150 training crops) | Contrast gain | Noise gain | Pixels clipped |
|---|---|---|---|
| Unprocessed | 1.00× | 1.00× | 1.4% |
| CLAHE 2.0 only | 1.81× | 2.18× | 0.7% |
| **CLAHE 2.0 + unsharp 1.0 (chosen)** | **2.42×** | **3.96×** | **3.8%** |
| CLAHE 2.0 + unsharp 1.5 | 2.74× | 4.87× | 6.3% |
| CLAHE 4.0 + unsharp 1.5 (strongest) | 3.48× | 6.55× | 10.5% |

| Sharpening method | Sharpness | Noise | Local contrast |
|---|---|---|---|
| CLAHE only | 1,800 | 6.7 | 27.6 |
| **CLAHE + unsharp mask (ours)** | 6,622 | **12.2** | 36.8 |
| CLAHE + 3 × 3 kernel (paper) | 31,798 | 23.4 | 49.5 |

![Before and after](../../reports/figures/week2_step1/02_zoom_before_after.png)

![Settings grid](../../reports/figures/week2_step1/03_settings_grid.png)

### 5.2 Step 2: YOLO detector and ROIs

Training took **53 minutes** and stopped after **49 epochs**; the best model is from **epoch 34**.

| Metric | Validation cows | **Test cows (unseen)** | Paper (Islam et al., 2024) |
|---|---|---|---|
| mAP@0.5 | 0.973 | **0.923** | 0.99 |
| mAP@0.5:0.95 | 0.655 | **0.445** | 0.82 |
| Precision | 0.971 | **0.927** | – |
| Recall | 0.960 | **0.929** | – |

**Box overlap with the hand-drawn box (635 test photos):** median IoU **0.772**. **93.9%** of detections overlap by at least 50%, 55.4% by at least 75%, and 6 photos (1%) got no detection.

| Split | Annotated photos cropped | Unannotated photos recovered | Median IoU (annotated) |
|---|---|---|---|
| Train | 3,110 of 3,116 | 189 of 397 | 0.893 |
| Validation | 665 of 668 | 18 of 59 | 0.852 |
| Test | 628 of 635 | 61 of 113 | 0.776 |
| **Total** | **4,403 (99.6%)** | **268 of 569 (47%)** | |

**4,671 ROI images** in total.

![YOLO training curves](../../reports/figures/week2_step2/01_yolo_training_curves.png)

![Test detections](../../reports/figures/week2_step2/03_test_detections.png)

![ROI samples](../../reports/figures/week2_step2/04_roi_samples.png)

![ROI grid, test cows](../../reports/figures/week2_step2/05_roi_grid_test.png)

### 5.3 Model development (run in Week 3)

The transfer-learning baselines were trained in the Week 3 notebook, so Weeks 2 and 3 share one training code base and one evaluation protocol:
- **Backbone:** ImageNet-pretrained **ResNet50** with a custom fully connected head (`ClassifierNet`, dropout 0.3).
- **Training:** AdamW (backbone lr 1e-4, head 1e-3), 1 warm-up epoch + **cosine learning-rate decay**, up to 30 epochs with early stopping (patience 8).
- **Baseline result (standard cross-entropy, Week 3 row 1):**
  - open-set Rank-1 on the unseen test cows: **66.6%** (95% CI 61.5–71.3);
  - closed-set Top-1 on held-out photos of the training cows: **74.9%** (best epoch 6).
- **Curves:** loss and accuracy are saved as `MPALA_week3/figures/baseline_resnet50_curves.png`.

**VGG16_BN** is supported by the same code (`backbone='vgg16_bn'`, Week 3 Section 11) but has **not been run yet**. It takes about twice as long as ResNet50.

---

## 6. Key Findings

1. **Preprocessing more than doubles local contrast.** CLAHE clip 2.0 + unsharp 1.0 gives 2.42× local contrast while keeping clipped pixels under 4%; one step stronger nearly doubles clipping (6.3%). Contrast always comes with noise, so the choice is set by detail loss (clipping), and clip 2.0 on 8 × 8 tiles is also the most widely used CLAHE setting.

2. **The unsharp mask beats the paper's 3 × 3 kernel on noise.** The kernel gives 35% more contrast but almost twice the noise (23.4 vs 12.2) and visibly speckles the texture. It stays in the module as an ablation option.

3. **Preprocessing cannot rescue bad photos.** Out-of-focus crops stay blurry, glare spots grow, and hair gets sharpened too. Tight cropping and capture quality matter more.

4. **The detector finds the muzzle in about 93% of unseen-cow photos** (mAP@0.5 0.923, recall 0.929). Tight boxes are harder: mAP@0.5:0.95 is 0.445 on test against 0.655 on validation.

5. **Test cows are clearly harder than validation cows.** The worst cases are photos taken from far away, where the muzzle is a few pixels wide (L29, L30), and dark, shadowed muzzles (048). This shows why scoring on separate, unseen animals matters, and it is a field-protocol lesson: photograph the muzzle close up.

6. **Mild overfitting, contained.** Training box loss kept falling (1.35 → 0.77) while validation loss flattened at about 1.2 from epoch 10. Early stopping and keeping the best epoch limit the effect.

7. **The detector recovers part of the annotation gap.** It found muzzles in 268 of the 569 unannotated photos (47%), at lower confidence (median 0.54–0.72 vs about 0.82), so these crops are kept but can be used separately.

8. **Below the paper's scores, but not like for like.** Our test set contains only animals the detector never saw, in uncontrolled field photos.

---

## 7. Limitations

- **VGG16_BN not trained yet**, and the classifier baselines stop early (best epoch 6), so their curves cover fewer than the 30–50 epochs in the brief. Early stopping is deliberate, to avoid overfitting.
- **Detector crops include some non-muzzles:** the Week 4 data check found 6 paint ID marks and 1 strip of fur cropped as muzzles.
- **Small, far-away muzzles** give blurry ROIs after enlargement. A minimum-box-size filter would remove them but has not been applied.
- **One training run** of the detector (seed 42), so there is no estimate of run-to-run variation.
- **Paper comparison:** the paper's split and photo conditions differ from ours, so its numbers are a reference, not a target.

---

