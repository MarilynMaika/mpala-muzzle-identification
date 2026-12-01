# MPALA Week 4: Robustness and Latency

## 1. Objective

Week 4 tests whether the Week 3 models are ready for the field, in two parts:

- **Part A: lossy JPEG compression (Student A).** Farmers in rural areas will often send muzzle photos over slow mobile networks, where images are heavily compressed. Part A measures how much identification and verification accuracy is lost when photos are saved as lossy JPEGs at **100%, 50% and 25% quality** (Pillow encoder).
- **Part B: CPU vs GPU latency, t-SNE and a data check (Student B).** Part B measures how fast the models identify a cow on a **CPU** (a laptop with no graphics card) versus a **GPU**, from a single crop up to the full pipeline from a phone photo. It also visualises how well the 128-d embeddings separate **unseen cows** with t-SNE, and checks the dataset for crops that are not muzzles (paint ID marks).

**No model is retrained.** Both parts re-evaluate the Week 3 checkpoints and embeddings, which are read only.

### Brief requirements

| Week 4 requirement | Where | Status |
|---|---|---|
| Lossy JPEG compression experiments (100%, 50%, 25% quality) | Part A, `04a_mpala_week4_jpeg.ipynb` | ✅ |
| CPU vs GPU inference latency benchmarks (ms/image) | Part B, `04b_mpala_week4_latency_tsne.ipynb` §6 | ✅ |
| t-SNE embedding cluster visualisations | Part B, `04b_mpala_week4_latency_tsne.ipynb` §7 | ✅ |
| *(extra)* Check for crops that are not muzzles | Part B §4 and §8 | ✅ |

---

## 2. Files

```text
MyDrive/MPALA/
├── MPALA_week2/                             # READ ONLY: roi_300.zip, roi_manifest.csv, YOLO detector
├── MPALA_week3/                             # READ ONLY: Week 3 code, checkpoints and results
│   ├── src/mpala_w3_*.py                    # imported, never modified
│   ├── checkpoints/                         # models under test
│   └── metrics/                             # week3_ablation_results.csv, test_embeddings_*.npz
└── MPALA_week4/
    ├── 04a_mpala_week4_jpeg.ipynb           # Part A: JPEG compression (Student A)
    ├── 04b_mpala_week4_latency_tsne.ipynb   # Part B: latency, t-SNE, data check (Student B)
    ├── README_week4.md                      # this file
    ├── src/
    │   ├── mpala_w4_common.py               # JPEG transform, model list, shared helpers (Part A)
    │   ├── mpala_w4_jpeg.py                 # compression experiment, tables and plots (Part A)
    │   └── mpala_w4_latency_tsne.py         # latency, t-SNE, paint-mark scan (Part B; written by the notebook)
    ├── metrics/
    │   ├── week4_jpeg_results.csv / .md     # A: all models x qualities x scenarios
    │   ├── week4_jpeg_sizes.csv             # A: mean file size per quality
    │   ├── week4_jpeg_<model>.json          # A: per-model cache (lets the notebook resume)
    │   ├── week4_latency.csv                # B: ms/image per model x device x precision x batch
    │   ├── week4_load_times.csv             # B: checkpoint load and GPU transfer times
    │   ├── week4_pipeline_latency.csv       # B: phone photo -> identity, step by step
    │   ├── week4_tsne_quality.csv           # B: silhouette, 1-NN accuracy, similarities
    │   ├── paint_scan.csv                   # B: colour score of every crop
    │   ├── excluded_images.csv              # B: crops that are not muzzles
    │   └── week4b_summary.json              # B: key numbers
    └── figures/
        ├── week4_jpeg_examples.png          # A: crops + 3x centre zoom at each quality
        ├── week4_jpeg_degradation.png       # A: Rank-1 / EER / closed-set Top-1 vs quality
        ├── week4_latency.png                # B: ms/image, CPU vs GPU, batch 1 and 32
        ├── week4_tsne.png                   # B: t-SNE of the three embedding models
        ├── week4_tsne_thumbnails.png        # B: t-SNE drawn with the muzzle photos
        ├── week4_paint_check_M96.png        # B: all crops of cow M96
        └── week4_paint_check_top48.png      # B: the 48 most colourful crops
```

---

## 3. How to Run

Both notebooks run in Google Colab on a **T4 GPU** runtime, in either order: they read the same Week 3 files and write different outputs.

### Part A: `04a_mpala_week4_jpeg.ipynb` (about 15–20 min)

1. Upload `mpala_w4_common.py` and `mpala_w4_jpeg.py` to `MPALA_week4/src/`, and the notebook to `MPALA_week4/`.
2. Open the notebook with a T4 GPU runtime and run the sections in order:

| Section | What it does | Time |
|---|---|---|
| 1. Setup | Mounts Drive, checks the GPU, adds the Week 3 and Week 4 `src/` folders | < 1 min |
| 2. Unzip | Extracts `roi_300.zip` to Colab's local SSD (skipped if already there) | 1–2 min |
| 3. Imports + splits | Same splits as Week 3; re-checks zero `animal_id` overlap (242 animals agree with the manifest) | < 1 min |
| 4. Examples | Saves `week4_jpeg_examples.png` | < 1 min |
| 5. Bandwidth | Mean file size per quality | < 1 min |
| 6. Experiment | All models × qualities × scenarios; table and plot | 10–15 min |
| 7. Sanity check | `original` rows must match the Week 3 test results | < 1 min |
| 8–9. Summary | Report-ready tables and a check that all output files exist | < 1 min |

**Resume:** each finished model is saved as `metrics/week4_jpeg_<model>.json` and skipped on re-run. Delete that file to re-run a model.

### Part B: `04b_mpala_week4_latency_tsne.ipynb` (about 20–30 min)

Upload only the notebook; it writes its own helper module (`mpala_w4_latency_tsne.py`) to `MPALA_week4/src/`. Then run all sections:

| Section | What it does | Time |
|---|---|---|
| 1. Setup | Mounts Drive, checks the GPU, writes the helper module | < 1 min |
| 2. Unzip | Extracts `roi_300.zip` (skipped if already there) | 1–2 min |
| 3. Splits | Same splits as Week 3; zero-overlap check | < 1 min |
| 4. Data check | Colour scan of all 4,671 crops, contact sheets, exclusion list | 2–3 min |
| 5. Models | Loads the five Week 3 models with the Week 3 `load_checkpoint` | < 1 min |
| 6. Latency | CPU vs GPU, batch 1 and 32, fp32 and fp16, load times, full pipeline | 10–15 min |
| 7. t-SNE | Sanity check against Week 3, cluster scores, t-SNE figures | 2–3 min |
| 8. Impact | Open-set Rank-1 with and without the excluded crops | < 1 min |
| 9. Summary | Key numbers and a check that all output files exist | < 1 min |

**Exclusion list:** Section 4 proposes crops above a colour threshold. **Review the two contact sheets and edit `EXCLUDE_KEYS` before saving** (see Section 5.3).

**Python 3.13 warnings (both notebooks):** a small cell hides the harmless DataLoader message `AssertionError: can only test a child process`.

---

## 4. Part A: Robustness to Lossy JPEG Compression (Student A)

### 4.1 Method

**Models tested** (Week 3 checkpoints):

| Model | Week 3 row | Checkpoint |
|---|---|---|
| WCE + heavy aug (ResNet50 classifier; penultimate features for retrieval) | 3 | `best_wce_aug_model.pth` |
| FaceNet ResNet50 + triplet loss (128-d embedding) | 4 | `best_facenet_triplet.pth` |
| FaceNet triplet, checkpoint chosen on validation cows (128-d) | v2 row 5 | `best_facenet_triplet_sel_model.pth` |

**Compression:** each 300×300 crop is re-saved with Pillow at quality 100, 50 or 25, using Pillow's default 4:2:0 chroma subsampling as phones and messaging apps do. It is decoded again before the usual resize and ImageNet normalisation. Compression happens **before** preprocessing, matching camera → upload → server. `original` = the photos as stored, i.e. the Week 3 test setting.

**Scenarios:**

| Scenario | Gallery (registration) photos | Query (field) photos | Meaning |
|---|---|---|---|
| `reference` | as stored | as stored | Week 3 baseline |
| `query_only` | as stored | compressed | Cows registered once with good photos; identification over a slow link. **Main result.** |
| `all` | compressed | compressed | The whole system runs over a slow link |

**Evaluation:** the same protocol and splits as Week 3.
- **Open-set:** 36 unseen test cows, 333 gallery and 356 query photos, cosine-similarity retrieval. Reports Rank-1 with 95% Wilson CI, mAP, ROC-AUC, EER and TAR@FAR1%.
- **Closed-set:** Top-1 on 658 held-out photos of the 170 training cows. In the `query_only` scenario only the held-out photos are compressed.
- **Δ:** change against `original` in percentage points (pp).

**Sanity check:** the `original` rows reproduce the Week 3 results exactly (67.4% / 61.0% / 64.0% Rank-1; 20.3% / 18.9% / 16.7% EER; 79.0% / 69.0% / 74.3% closed-set Top-1), so the pipeline is unchanged.

### 4.2 Results

#### Bandwidth (mean size of a 300×300 test crop)

| Quality | Mean size | vs original |
|---|---|---|
| original | 48.6 KB | 100% |
| 100% | 80.0 KB | 165% |
| 50% | 16.3 KB | 34% |
| 25% | 11.0 KB | 23% |

At 100% the file is *larger* than the stored one because the stored crops are already JPEGs; re-saving at maximum quality adds bytes but no detail.

#### Open-set identification and verification (36 unseen test cows)

| Model | Quality | Scenario | Rank-1 | 95% CI | Δ Rank-1 | mAP | EER | Δ EER | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| **WCE + heavy aug** | original | reference | 67.4% | 62–72 | – | 54.4% | 20.3% | – | 87.7% |
| | 100% | query_only | 68.0% | 63–73 | +0.6 | 54.6% | 20.2% | −0.1 | 87.7% |
| | 100% | all | 67.4% | 62–72 | 0.0 | 54.6% | 20.3% | 0.0 | 87.8% |
| | 50% | query_only | 68.0% | 63–73 | +0.6 | 53.0% | 21.2% | +1.0 | 86.7% |
| | 50% | all | 63.8% | 59–69 | −3.7 | 52.9% | 21.3% | +1.1 | 87.3% |
| | 25% | query_only | 61.0% | 56–66 | −6.5 | 49.3% | 23.5% | +3.2 | 84.8% |
| | 25% | all | 63.8% | 59–69 | −3.7 | 51.9% | 21.8% | +1.6 | 86.5% |
| **FaceNet triplet (row 4)** | original | reference | 61.0% | 56–66 | – | 47.6% | 18.9% | – | 89.5% |
| | 100% | query_only | 61.2% | 56–66 | +0.3 | 47.8% | 18.9% | 0.0 | 89.5% |
| | 100% | all | 61.5% | 56–66 | +0.6 | 47.7% | 18.9% | 0.0 | 89.5% |
| | 50% | query_only | 53.9% | 49–59 | −7.0 | 44.1% | 19.9% | +1.1 | 88.5% |
| | 50% | all | 55.6% | 50–61 | −5.3 | 45.6% | 20.4% | +1.5 | 88.4% |
| | 25% | query_only | 43.5% | 38–49 | **−17.4** | 37.3% | 21.7% | +2.9 | 86.9% |
| | 25% | all | 54.5% | 49–60 | −6.5 | 44.1% | 21.0% | +2.1 | 87.7% |
| **FaceNet triplet, val-cow selection (v2 row 5)** | original | reference | 64.0% | 59–69 | – | 52.0% | **16.7%** | – | 91.6% |
| | 100% | query_only | 64.3% | 59–69 | +0.3 | 52.3% | 16.6% | 0.0 | 91.6% |
| | 100% | all | 64.3% | 59–69 | +0.3 | 52.3% | 16.7% | 0.0 | 91.6% |
| | 50% | query_only | 60.7% | 56–66 | −3.4 | 49.9% | 16.5% | −0.1 | 91.7% |
| | 50% | all | 62.6% | 58–68 | −1.4 | 50.9% | 16.8% | +0.2 | 91.6% |
| | 25% | query_only | 51.1% | 46–56 | **−12.9** | 44.7% | 17.7% | +1.1 | 90.8% |
| | 25% | all | 60.1% | 55–65 | −3.9 | 48.7% | 18.1% | +1.4 | 90.8% |

#### Closed-set identification (170 seen cows, 658 held-out photos)

| Model | original | 100% q-only | 50% q-only | 25% q-only | 50% all | 25% all |
|---|---|---|---|---|---|---|
| WCE + heavy aug | 79.0% | 78.9% (−0.2) | 75.7% (−3.3) | 68.4% (−10.6) | 75.7% (−3.3) | 68.4% (−10.6) |
| FaceNet triplet (row 4) | 69.0% | 69.1% (+0.2) | 59.6% (−9.4) | 46.8% (**−22.2**) | 65.5% (−3.5) | 62.6% (−6.4) |
| FaceNet triplet, val-cow selection | 74.3% | 74.2% (−0.2) | 71.3% (−3.0) | 62.3% (−12.0) | 73.1% (−1.2) | 70.2% (−4.1) |

The classifier scores closed-set photos with its own outputs, so its `query_only` and `all` columns are identical. The FaceNet models match against the fit photos, which stay clean in `query_only` and are compressed in `all`.

![Degradation](figures/week4_jpeg_degradation.png)

### 4.3 Key Findings (Part A)

1. **100% quality is harmless.** Every metric for every model changes by ≤0.6 pp, which is noise. Re-saving at maximum quality doesn't hurt accuracy, but it also doesn't save bandwidth.

2. **50% quality is the practical sweet spot.** Files shrink to **34%** of their stored size (16.3 KB per crop). In the realistic `query_only` scenario:
   - **WCE classifier:** no loss in Rank-1 (68.0%) and only +1.0 pp EER.
   - **Val-cow-selected FaceNet:** loses 3.4 pp Rank-1, inside its confidence interval, with **no loss in EER** (16.5%).
   - **Original FaceNet (row 4):** the most sensitive model, at −7.0 pp Rank-1 and −9.4 pp closed-set Top-1.

3. **25% quality causes significant losses.** Files are 23% of the stored size (11.0 KB), but in `query_only`:
   - **Original FaceNet:** Rank-1 falls 17.4 pp, to 43.5% (CI 38–49 vs 56–66, no overlap), and closed-set Top-1 falls 22.2 pp.
   - **Val-cow-selected FaceNet:** falls 12.9 pp, to 51.1% (CI 46–56 vs 59–69, no overlap).
   - **WCE classifier:** loses the least, 6.5 pp, with intervals still overlapping.

   Blocky 8×8 artefacts visibly blur the fine bead and ridge texture (`week4_jpeg_examples.png`), which is exactly the detail the 128-d embeddings depend on.

4. **Verification is far more robust than identification.** EER rises by at most 3.2 pp even at 25%. The val-cow-selected FaceNet keeps the **lowest EER at every quality** (16.5–18.1%). For a yes/no "is this the registered cow?" check, compression is much less of a problem than for picking one cow out of 36.

5. **Mismatched quality hurts more than low quality.** At 25%, compressing the gallery as well (`all`) gives *better* Rank-1 than compressing only the queries:
   - **Original FaceNet:** 54.5% vs 43.5%.
   - **Val-cow-selected FaceNet:** 60.1% vs 51.1%.
   - **WCE classifier:** 63.8% vs 61.0%.

   When registration and field photos carry the same artefacts, they still match each other. A clean gallery compared with heavily compressed queries creates a domain gap.

6. **Most robust overall:**
   - **WCE + heavy aug** for identification: smallest Rank-1 and closed-set losses.
   - **FaceNet val-cow selection** for verification: best EER and ROC-AUC at every quality.
   - The original FaceNet checkpoint (row 4) is the least robust on every metric.

---

## 5. Part B: Latency, t-SNE and Data Check (Student B)

### 5.1 CPU vs GPU inference latency

**Method.** All five Week 3 models were loaded with the Week 3 code's own `load_checkpoint` (all ResNet50, about 24 M parameters) and timed on **64 real 300×300 test crops** with the exact Week 3 test-time preprocessing.
- **Settings:** batch 1 (one photo at a time, the field situation) and batch 32 (bulk processing); CPU fp32, GPU fp32 and GPU fp16 (`torch.autocast`).
- **Timing:** the median of repeated runs after warm-up runs, under `torch.inference_mode`; GPU runs wait for the GPU to finish (`cuda.synchronize`). Results are in **milliseconds per image**.
- **Hardware:** Colab Tesla T4 GPU; Intel Xeon @ 2.00 GHz CPU, with **one PyTorch thread** (Colab's allocation).

**Batch 1: milliseconds per image** (lower is better)

| Model | CPU fp32 | GPU fp32 | GPU fp16 | GPU speed-up (fp32) |
|---|---|---|---|---|
| WCE + heavy aug (row 3) | 203.9 | 6.9 | 7.9 | 29× |
| FaceNet triplet (row 4) | 202.3 | 7.1 | 8.1 | 28× |
| FaceNet triplet, val-cow selection (row 5) | 205.6 | 7.3 | 8.2 | 28× |
| v2 classifier (row 6) | 375.8 | 9.9 | 8.0 | 38× |
| v2 ArcFace + triplet (row 7) | 272.9 | 10.2 | 10.8 | 27× |

**Batch 32: images per second** (higher is better)

| Model | CPU fp32 | GPU fp32 | GPU fp16 |
|---|---|---|---|
| WCE + heavy aug (row 3) | 2.9 | 204 | 379 |
| FaceNet triplet (row 4) | 2.5 | 198 | 370 |
| FaceNet triplet, val-cow selection (row 5) | 2.7 | 194 | 360 |
| v2 classifier (row 6) | 2.0 | 144 | 262 |
| v2 ArcFace + triplet (row 7) | 2.0 | 135 | 256 |

**Start-up cost:** each checkpoint is about 95 MB and loads from Drive in **0.51–0.69 s**; moving it to the GPU takes 0.04–0.05 s. This is paid once when the app starts.

![Latency](figures/week4_latency.png)

### 5.2 Full pipeline: from a phone photo to an identity

Every step of field use is timed, using a synthetic 4032 × 3024 (12 MP) photo, since speed depends on image size, not content, and the median Week 1 muzzle box (1,385 px). The recognition model is the val-cow-selected FaceNet (best verification in Week 3).

| Step | CPU (ms) | GPU (ms) |
|---|---|---|
| Decode 12 MP JPEG (CPU) | 194.7 | 194.7 |
| YOLOv8n muzzle detection (640 px) | 89.3 | 8.2 |
| Crop + CLAHE + unsharp mask (CPU, Week 2) | 15.6 | 15.6 |
| Week 3 preprocessing (CPU) | 3.4 | 3.4 |
| FaceNet triplet, val-cow selection | 205.6 | 7.3 |
| **Total per photo** | **508.6** | **229.2** |

Matching the embedding against the registered herd (a few hundred cosine similarities) takes well under 1 ms and is left out.

### 5.3 t-SNE of the 128-d embeddings

**Method.** The three embedding models' saved test embeddings (689 photos of the 36 unseen test cows) were projected to 2-D with t-SNE (cosine distance, perplexity 30, PCA initialisation, seed 42). The 10 cows with the most photos are coloured. Because t-SNE pictures can mislead, cluster quality is also measured in the full 128-d space:
- **Silhouette** (−1 to 1): how much closer each photo is to its own cow than to the nearest other cow.
- **1-NN accuracy:** the share of photos whose most similar other photo shows the same cow.
- **Mean cosine similarity** between photos of the same cow and of different cows.

**Sanity check:** Rank-1 recomputed from the saved embeddings matches Week 3 to within 0.05 pp (61.0% / 64.0% / 64.9%), so these are the embeddings behind the Week 3 results.

| Model | Silhouette | 1-NN accuracy | Similarity, same cow | Similarity, different cows | Week 3 Rank-1 |
|---|---|---|---|---|---|
| FaceNet triplet (row 4) | 0.126 | 91.7% | 0.66 | 0.22 | 61.0% |
| FaceNet triplet, val-cow selection (row 5) | 0.167 | 92.7% | 0.61 | **0.11** | 64.0% |
| v2 ArcFace + triplet (row 7) | **0.177** | **94.6%** | 0.36 | **0.05** | 64.9% |

![t-SNE](figures/week4_tsne.png)

![t-SNE thumbnails](figures/week4_tsne_thumbnails.png)

### 5.4 Data check: crops that are not muzzles

The Week 3 augmentation preview showed that one training crop of cow **M96** is a **blue paint ID mark** on the body, not a muzzle. All 4,671 ROI crops were scored by the share of strongly blue, green or purple pixels (muzzles, skin and coats are grey, black, pink or brown), and the top-scoring crops were reviewed by eye.

- **The score alone is not enough.** 71 crops scored above 0.15, but most are genuine muzzles: grey and black muzzles turn blue-tinted after CLAHE. After visual review, **7 crops are not muzzles**:

| Cow | Split | Crop | What it is |
|---|---|---|---|
| M49 | train | `IMG_4969` | paint ID mark |
| M57 | train | `IMG_5075` | paint ID mark |
| M86 | test | `20261107_175330` | paint ID mark |
| M92 | train | `20261107_180837` | paint ID mark |
| M96 | train | `20261107_181510` | paint ID mark |
| M97 | test | `20261107_181628` | paint ID mark |
| 017 | train | `cattle_017_34` | narrow strip of fur |

- **Where they come from:** the field team photographed each cow's painted number to record its ID (e.g. M96's paint photo was taken a minute before its muzzle photos), and the YOLO detector then cropped it as if it were a muzzle.
- **Effect on results:** removing even the six test photos on the unreviewed list changes open-set Rank-1 by at most **0.3 pp** (64.0% → 63.7% for row 5), far inside the ±5 pp confidence interval. **The Week 3 open-set results stand.** The four paint marks in the training split teach a painted number rather than a muzzle, so they should be left out of future training.
- **Label errors found on the way:** file `cattle_066_23` is tagged **`0656`** (should be `066`), and one cow is tagged **`MM105`** (should be `M105`). Each typo splits one cow into two IDs.

### 5.5 Key Findings (Part B)

1. **The GPU is about 30× faster for one photo:** about **7 ms** per image on the T4 against about **204 ms** on the CPU for the Week 3 models, i.e. 140 versus 5 photos per second.

2. **The v2 backbone costs CPU time.** The last-stride-1 v2 models are 1.3–1.8× slower on the CPU (273–376 ms) because their final feature map is 19 × 19 instead of 10 × 10. On the GPU the extra cost is small (10 ms).

3. **fp16 helps only in batches.** At batch 1 it is slightly slower than fp32 (7.9 vs 6.9 ms), because one image is too little work to keep the GPU busy. At batch 32 it nearly doubles throughput, to **about 380 photos per second**: the right setting for registering a whole herd.

4. **Identification runs on a CPU in about half a second.** From a 12 MP phone photo to an identity takes **0.51 s on the CPU alone** and 0.23 s with a GPU, so a laptop with no graphics card is enough for field use. With a GPU, decoding the photo is 85% of the time, so shrinking photos on the phone would help more than a faster model.

5. **Embeddings form clusters, but they overlap.** Silhouette scores are low (0.13–0.18), consistent with Rank-1 of 61–65%. The models rank in the same order on cluster quality as on Week 3 Rank-1. In the t-SNE plots, many cows form compact islands (e.g. M94), most cows split into two or three islands (separate photo sessions or angles), and some groups of cows overlap in every model (L21, L29 and L30; 002 and 021).

6. **The val-cow-selected FaceNet wins by pushing different cows apart.** Its different-cow similarity halves compared with row 4 (0.22 → 0.11) while same-cow similarity barely changes, which explains its best-in-class EER in Week 3.

7. **1-NN accuracy (92–95%) overstates performance** because of burst photos: a photo can match its own near-identical twin taken a second earlier. The Week 3 Rank-1 protocol keeps each burst on one side of gallery and query, so it is the honest measure.

8. **The data contains a few non-muzzle crops and ID typos.** They don't change the Week 3 open-set results, but they should be fixed in Roboflow before any re-export or retraining.

---

## 6. Recommendations for Deployment

- **Upload quality (Part A):** compress field photos to **JPEG quality ≈ 50**. That's about a 3× bandwidth saving over the stored crops with no significant accuracy loss for the WCE classifier or the val-cow-selected FaceNet.
- **Avoid 25%** for identification (Part A). If bandwidth forces it, **register cows at the same quality** as field photos (scenario `all`), which recovers 3–11 pp of Rank-1 compared with a clean gallery.
- **Hardware (Part B):** a **CPU-only laptop is enough** for identifying one cow at a time (about 0.5 s per photo). Use a GPU with **fp16 and batches** only for bulk work such as registering a herd (about 380 crops per second).
- **Model choice:**
  - For CPU use, prefer the original-backbone models (about 200 ms) over the v2 last-stride-1 models (273–376 ms).
  - The **val-cow-selected FaceNet** combines CPU speed, the best verification (EER 16.7%) and good robustness to compression.
- **Phone side (Part B):** resize photos on the phone before upload. Decoding a full 12 MP photo is the slowest step once a GPU is used, and only the muzzle needs full detail.
- **Training (Part A):** JPEG artefacts should become part of training augmentation. The Week 3 v2 `heavy_v2` pipeline already includes JPEG quality 50–95, but the v2 models were not tested in Part A.
- **Data (Part B):**
  - Remove the 7 non-muzzle crops and fix the `0656` and `MM105` tags in Roboflow.
  - Ask the field team to photograph the painted ID **separately** from the muzzle photo set, or tag it so it is skipped.

---

## 7. Limitations

- **Small test set:** only 36 test cows (356 query photos), so Rank-1 confidence intervals are about ±5 pp. Changes smaller than that are not significant.
- **Already-compressed photos (A):** the stored crops are already JPEGs, so "original" means as stored, not raw camera output. True losses from a raw photo could be slightly larger.
- **Pillow only (A):** one encoder with 4:2:0 subsampling was used. Phone encoders and messaging apps (e.g. WhatsApp) may resize or apply different settings.
- **One run per model (A, B):** each checkpoint was evaluated once, with no repeated seeds.
- **Colab hardware (B):** the CPU was a virtual Xeon with one PyTorch thread, so CPU latencies are pessimistic; a multi-core laptop would very likely be faster. Real field devices were not tested.
- **Synthetic pipeline photo (B):** JPEG decode time was measured on random noise, which compresses poorly and decodes more slowly than a real photo, so 195 ms is an upper bound.
- **t-SNE (B):** distances between clusters and cluster sizes in a t-SNE plot carry little meaning; conclusions rest on the 128-d scores. Only the 10 cows with the most photos are coloured.
- **Paint-mark scan (B):** the colour score finds blue, green and purple marks only; red or white marks would be missed. Crops ranked below the top 48 were not all inspected by eye.

---

## 8. Task Division

| Component | Kemo Dibassy | Marilyn Sevidzem |
|---|---|---|
| Week 4 (brief) | Lossy JPEG compression experiments (100%, 50%, 25%), bandwidth analysis, `query_only` / `all` scenarios | CPU vs GPU inference latency benchmarks (ms/image), t-SNE embedding visualisations |
| Extensions | Sanity check against Week 3, deployment recommendations for upload quality | Full-pipeline latency (photo → identity), cluster-quality scores, non-muzzle crop check and label-error audit |
| Notebook | `04a_mpala_week4_jpeg.ipynb` | `04b_mpala_week4_latency_tsne.ipynb` |
