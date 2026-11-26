# MPALA Cattle Muzzle Identification

Identifying individual cattle from photos of their **muzzle print**, the unique pattern of beads and ridges on the nose, which works like a human fingerprint. Photos were collected in the field at MPALA and annotated in Roboflow.

**Course:** DSA4050 (FS26) · **Team:** Marilyn M. Sevidzem · `<Teammate name>`

> **Progress at a glance:** see the [progress table](#progress) below and the dated log in [`PROGRESS.md`](PROGRESS.md).

---

## Pipeline

```mermaid
flowchart LR
    A[Field photos<br/>4,994 images, 244 cows] --> B[Roboflow<br/>muzzle boxes]
    B --> C[Week 0<br/>Export + cow IDs<br/>animal-disjoint split]
    C --> D[Week 1<br/>EDA]
    C --> E[Week 2 Step 1<br/>Preprocessing<br/>CLAHE + unsharp mask]
    E --> F[Week 2 Step 2<br/>YOLO muzzle detector<br/>300x300 ROI crops]
    F --> G[Week 2 Step 3<br/>ResNet50 / VGG16_BN<br/>baselines]
    G --> H[Week 3<br/>Weighted CE, augmentation,<br/>triplet embeddings]
    H --> I[Week 4<br/>Robustness + report]
```

## Progress

| Stage | Notebook | Status | Main output |
|---|---|---|---|
| **Week 0**: Roboflow export, cow IDs, split | [`00_roboflow_export_and_split`](notebooks/week0_export/00_roboflow_export_and_split.ipynb) | ✅ Done | `splits.csv` (170 / 36 / 36 cows), data package on Drive |
| **Week 1**: EDA + data splitter | [`01_week1_eda`](notebooks/week1_eda/01_week1_eda.ipynb) | ✅ Done | 14 figures, `eda_summary.json` |
| **Week 1**: PyTorch Dataset over cow folders | [`src/mpala_data.py`](src/mpala_data.py) | ✅ Written · ⏳ demo cell to run | `MuzzleDataset`, `verify_split` |
| **Week 2 Step 1**: Preprocessing module | [`02a_step1_preprocessing`](notebooks/week2_preprocessing_detection/02a_step1_preprocessing.ipynb) | ✅ Done | [`src/mpala_preprocess.py`](src/mpala_preprocess.py), settings, 6 figures |
| **Week 2 Step 2**: YOLO detection + ROI crops | [`02b_step2_yolo_roi`](notebooks/week2_preprocessing_detection/02b_step2_yolo_roi.ipynb) | 🟡 Ready, waiting for Colab GPU quota | detector, `roi_300.zip` |
| **Week 2 Step 3**: ResNet50 / VGG16_BN baselines | — | ⬜ To do | loss/accuracy curves (30–50 epochs) |
| **Week 3**: Weighted CE, augmentation, triplet loss | — | ⬜ To do | ablation table |
| **Week 4**: Compression, latency, t-SNE, report | — | ⬜ To do | final report |

---

## Results so far

### Week 0: Export and split
* **4,994** images exported from Roboflow (one class, `muzzle`) and matched to **244 cows** (0 images without an ID). Cow IDs come from the Roboflow **tag** (e.g. `M94`) or from the **filename** (`cattle_003_3.JPG` → `003`).
* **570** images have no muzzle box (an annotation gap, listed in `missing_boxes.csv`); 6 have two boxes (the larger is kept).
* **Animal-disjoint split**: every cow is in exactly one split, with **zero overlap** (checked automatically):

| Split | Cows | Images |
|---|---|---|
| Train | 170 (70%) | 3,116 (70.5%) |
| Validation | 36 (15%) | 668 (15.1%) |
| Test | 36 (15%) | 635 (14.4%) |

This is the brief's 70% train / 30% held-out, with the held-out part divided equally into validation and test. 2 cows with fewer than 4 usable photos were excluded.

### Week 1: EDA highlights

| Finding | Number | What it means |
|---|---|---|
| Photos per cow | median 15, range 2–62, Gini 0.30 | Moderate imbalance → Weighted Cross-Entropy (weights 0.30–4.58) |
| Capture light (timed photos) | 423 morning · 438 afternoon · 0 midday | Matches the field protocol (early-morning / afternoon natural light) |
| Field days | 7 Nov (34 cows) · 9 Nov (23 cows) | From date-stamped filenames |
| Devices | 6000×4000 (24 MP, 1,675 imgs) and 12 MP phone sizes | Mixed devices → CLAHE and sharpening for consistency |
| Muzzle box size | median short side 1,385 px; only 4.1% < 300 px | Crops keep fine detail at 300 × 300 |
| Image quality | median sharpness 538; 155 crops with heavy glare | Thresholds for filtering are data-driven |
| Near-duplicate burst photos | 317 images (7.2%) | Must not be split across gallery and query at evaluation |

<p align="center">
  <img src="reports/figures/week1/01_images_per_cow.png" width="90%"><br>
  <em>Photos per cow: sorted counts, distribution and cumulative share.</em>
</p>
<p align="center">
  <img src="reports/figures/week1/09b_within_cow_variation.png" width="60%"><br>
  <em>Five muzzle crops for each of six cows: the pattern stays the same while pose and light change.</em>
</p>

All 14 Week 1 figures are in [`reports/figures/week1/`](reports/figures/week1/), and the full write-up is in [`reports/week1_summary.md`](reports/week1_summary.md).

### Week 2 Step 1: Preprocessing

**crop → resize to 300 × 300 (letterbox, no stretching) → CLAHE (clip 2.0, 8 × 8) → unsharp mask (radius 1.5, strength 1.0)**

| Setting (150 training crops) | Contrast gain | Noise gain | Pixels clipped |
|---|---|---|---|
| Unprocessed | 1.00× | 1.00× | 1.4% |
| CLAHE 2.0 only | 1.81× | 2.18× | 0.7% |
| **CLAHE 2.0 + unsharp 1.0 (chosen)** | **2.42×** | **3.96×** | **3.8%** |
| CLAHE 4.0 + unsharp 1.5 (strongest) | 3.48× | 6.55× | 10.5% |

<p align="center">
  <img src="reports/figures/week2_step1/02_zoom_before_after.png" width="90%"><br>
  <em>Centre of five muzzles before (top) and after (bottom) preprocessing: beads and ridges become clearer.</em>
</p>

Full write-up: [`reports/week2_step1_summary.md`](reports/week2_step1_summary.md).

---

## Repository structure

```
mpala-muzzle-id/
├── README.md                  ← this page: overview, progress, results
├── PROGRESS.md                ← dated log: what was done, by whom, problems, next steps
├── CONTRIBUTING.md            ← how the two of us work together on GitHub + Colab
├── requirements.txt
├── notebooks/                 ← run in Google Colab, in this order
│   ├── week0_export/00_roboflow_export_and_split.ipynb
│   ├── week1_eda/01_week1_eda.ipynb
│   └── week2_preprocessing_detection/
│       ├── 02a_step1_preprocessing.ipynb
│       └── 02b_step2_yolo_roi.ipynb
├── src/                       ← reusable Python modules
│   ├── mpala_data.py          ← animal-disjoint splitter + PyTorch Dataset
│   └── mpala_preprocess.py    ← CLAHE + unsharp mask + 300x300 module
├── data/                      ← small tables only (images live on Drive/Roboflow)
│   └── README.md
├── reports/
│   ├── week1_summary.md
│   ├── week2_step1_summary.md
│   └── figures/week1/, figures/week2_step1/
└── docs/
    ├── decisions.md           ← key design decisions and why
    └── field_protocol.md      ← how the photos were taken
```

## How to reproduce

All notebooks run in **Google Colab**. Images are **not** stored in this repository (about 5.7 GB); they come from Roboflow, and intermediate packages are kept on Google Drive.

1. **Colab secret:** add `ROBOFLOW_API_KEY` (key icon in the left sidebar, notebook access on).
2. Run [`00_roboflow_export_and_split`](notebooks/week0_export/00_roboflow_export_and_split.ipynb). It downloads Roboflow version 1, recovers cow IDs, makes `splits.csv` and saves `mpala_week1_lite.zip` to Drive.
3. Run [`01_week1_eda`](notebooks/week1_eda/01_week1_eda.ipynb) (reads `mpala_week1_lite.zip` from Drive).
4. Run [`02a_step1_preprocessing`](notebooks/week2_preprocessing_detection/02a_step1_preprocessing.ipynb) (no GPU needed; saves `week2_step1_outputs.zip`).
5. Run [`02b_step2_yolo_roi`](notebooks/week2_preprocessing_detection/02b_step2_yolo_roi.ipynb) on a **T4 GPU** runtime.

The split is fixed by `SEED = 42`, so re-running gives the same `splits.csv`. See [`data/README.md`](data/README.md) for where each file lives.

**Why Week 2 is split into several notebooks:** the full Week 2 pipeline takes about 1.5–2 hours on Colab, which often disconnects long sessions. Each notebook is a self-contained stage that saves its outputs to Google Drive, so a disconnect only affects one stage, and the next stage reads the saved outputs. The stages also need different resources: Step 1 needs no GPU, Step 2 needs a GPU and the Roboflow data, and Step 3 needs only the 300 × 300 crops.

## Team contributions

| Member | Main responsibilities |
|---|---|
| Marilyn M. Sevidzem | `<fill in: e.g. Roboflow export, EDA, preprocessing>` |
| `<Teammate name>` | `<fill in: e.g. field capture, annotation, metadata>` |

Detailed, dated contributions are in [`PROGRESS.md`](PROGRESS.md) and in the commit history.

## Reference
Islam et al. (2024), cattle muzzle identification (reference paper provided with the project brief). Used for the 3 × 3 sharpening baseline, the YOLOv5 muzzle-detection benchmark (mAP@0.5 = 0.99, mAP@0.5:0.95 = 0.82), and the triplet-loss design planned for Week 3.
