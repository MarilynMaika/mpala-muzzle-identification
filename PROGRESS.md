# Progress log

One entry per work session, newest first. Each entry says **what was done, by whom, what went wrong and what is next**. Add yours at the top when you finish a session, and commit it together with your notebook changes.

Template:
```
## YYYY-MM-DD: <short title>  (<who>)
**Done:** ...
**Decisions:** ...
**Problems / blockers:** ...
**Next:** ...
```

---

## 2026-11-26: Week 2 Step 1 preprocessing; GitHub repository set up  (Marilyn)
**Done:**
- Ran `02a_step1_preprocessing`: built `src/mpala_preprocess.py` (crop → 300 × 300 letterbox → CLAHE → unsharp mask).
- Tested a grid of 5 CLAHE clip limits × 4 sharpening strengths on 150 training crops, and compared the unsharp mask with the paper's 3 × 3 kernel.
- Chose CLAHE clip 2.0 + unsharp 1.0: contrast 2.42×, clipped pixels 3.8% (vs 6.3% one step stronger).
- Prepared `02b_step2_yolo_roi` (YOLOv8 detector trained on train cows only, ROI extraction to 300 × 300).
- Created this repository with notebooks, source modules, figures and documentation.

**Decisions:**
- Unsharp mask over the paper's 3 × 3 kernel: 35% less contrast but about half the noise (see `docs/decisions.md`).
- Resize *before* enhancement, so every muzzle is processed at the same scale.
- Week 2 split into separate notebooks that save to Drive (Colab disconnects).

**Problems / blockers:**
- Colab GPU quota reached; Step 2 is waiting for the quota to renew.

**Next:** run Step 2 (YOLO + ROI), then build Step 3 (ResNet50 / VGG16_BN baselines, 30–50 epochs).

---

## 2026-11-26: Week 1 EDA  (Marilyn)
**Done:**
- Ran `01_week1_eda` on the lite data package: 10 sections, 14 figures, `eda_summary.json`.
- Added plain-language explanations to every result for the presentation.
- Wrote `src/mpala_data.py`: a standalone animal-disjoint splitter, a leakage check and a PyTorch `MuzzleDataset` that iterates over cow folders.

**Findings:** 4,424 usable images; 15 photos per cow (median, range 2–62); morning/afternoon capture confirmed (423 / 438, none at midday); 570 unannotated images across 152 cows; 7.2% near-duplicate burst photos.

**Problems / blockers:**
- The full data zip (5.66 GB) did not fit on Google Drive → made a **lite package** (full-resolution muzzle crops + 1280 px previews, 4.5 GB), now Section 11 of the export notebook.
- USIU blocks rclone access to OneDrive ("Need admin approval") → using Google Drive; permission to be requested from IT.

**Next:** run the `MuzzleDataset` demo cell; confirm camera models and the 1908 × 4032 image shape with the field team.

---

## 2026-11-25: Week 0 Roboflow export and split  (Marilyn)
**Done:**
- Generated Roboflow dataset version 1 (Auto-Orient only, no resize, no augmentation): 4,994 images, one class `muzzle`.
- Wrote `00_roboflow_export_and_split`: downloads the version and recovers each cow's ID from the Roboflow tag or the filename (all 4,994 matched, 244 cows).
- Converted the boxes to pixels, audited the labels, and made the animal-disjoint split.

**Decisions:**
- Re-split by **animal**, not by image (Roboflow's own split mixes the same cow across train and test).
- 70 / 15 / 15 by animal, stratified by photo count, seed 42; cows with fewer than 4 usable photos excluded.

**Results:** 170 / 36 / 36 cows; zero overlap (checked).

**Problems / blockers:**
- Roboflow exports lose folder names and tags → IDs recovered through the Roboflow API.
- 570 images were never annotated → kept out for now and documented.
