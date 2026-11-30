# MPALA Week 4 (Student A): Robustness to Lossy JPEG Compression

**Course:** DSA4050A — Deep Learning for Computer Vision
**Project:** MPALA (Muzzle Pattern Analysis & Livestock Authentication)
**Environment:** Google Colab (NVIDIA Tesla T4, PyTorch 2.14) & Google Drive
**Owner:** Student A (Week 4 task split: Student A = compression robustness; Student B = latency and t-SNE)

## 1. Objective

Farmers in rural areas will often send muzzle photos over slow mobile networks, where images are heavily compressed. This experiment measures how much identification and verification accuracy is lost when photos are saved as lossy JPEGs at **100%, 50% and 25% quality** (Pillow encoder), as required by the Week 4 brief.

No model is retrained: the Week 3 checkpoints are re-evaluated on compressed copies of the same photos.

## 2. Files

```text
MyDrive/MPALA/
├── MPALA_week3/                         # READ ONLY: Week 3 code, checkpoints and results
│   ├── src/mpala_w3_*.py                # imported, never modified
│   ├── checkpoints/                     # models under test
│   └── metrics/week3_ablation_results.csv
└── MPALA_week4/
    ├── 04a_week4_jpeg_studentA.ipynb    # Student A notebook (this experiment)
    ├── README_week4_studentA.md         # this file
    ├── src/
    │   ├── mpala_w4_common.py           # JPEG transform, model list, shared helpers (shared file)
    │   └── mpala_w4_jpeg.py             # compression experiment, tables and plots (Student A)
    ├── metrics/
    │   ├── week4_jpeg_results.csv / .md # all models x qualities x scenarios
    │   ├── week4_jpeg_sizes.csv         # mean file size per quality
    │   └── week4_jpeg_<model>.json      # per-model cache (lets the notebook resume)
    └── figures/
        ├── week4_jpeg_examples.png      # crops + 3x centre zoom at each quality
        └── week4_jpeg_degradation.png   # Rank-1 / EER / closed-set Top-1 vs quality
```

## 3. How to Run

1. Upload `mpala_w4_common.py` and `mpala_w4_jpeg.py` to `MPALA_week4/src/`, and the notebook to `MPALA_week4/`.
2. Open `04a_week4_jpeg_studentA.ipynb` in Colab with a **T4 GPU** runtime.
3. Run the sections in order:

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

**Python 3.13 warnings:** the notebook runs a small cell after Section 3 that hides the harmless DataLoader message `AssertionError: can only test a child process`.

## 4. Method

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

## 5. Results

### Bandwidth (mean size of a 300×300 test crop)

| Quality | Mean size | vs original |
|---|---|---|
| original | 48.6 KB | 100% |
| 100% | 80.0 KB | 165% |
| 50% | 16.3 KB | 34% |
| 25% | 11.0 KB | 23% |

At 100% the file is *larger* than the stored one because the stored crops are already JPEGs; re-saving at maximum quality adds bytes but no detail.

### Open-set identification and verification (36 unseen test cows)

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

### Closed-set identification (170 seen cows, 658 held-out photos)

| Model | original | 100% q-only | 50% q-only | 25% q-only | 50% all | 25% all |
|---|---|---|---|---|---|---|
| WCE + heavy aug | 79.0% | 78.9% (−0.2) | 75.7% (−3.3) | 68.4% (−10.6) | 75.7% (−3.3) | 68.4% (−10.6) |
| FaceNet triplet (row 4) | 69.0% | 69.1% (+0.2) | 59.6% (−9.4) | 46.8% (**−22.2**) | 65.5% (−3.5) | 62.6% (−6.4) |
| FaceNet triplet, val-cow selection | 74.3% | 74.2% (−0.2) | 71.3% (−3.0) | 62.3% (−12.0) | 73.1% (−1.2) | 70.2% (−4.1) |

The classifier scores closed-set photos with its own outputs, so its `query_only` and `all` columns are identical. The FaceNet models match against the fit photos, which stay clean in `query_only` and are compressed in `all`.

![Degradation](figures/week4_jpeg_degradation.png)

## 6. Key Findings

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

## 7. Recommendations for Deployment

- **Upload quality:** compress field photos to **JPEG quality ≈ 50**. That's about a 3× bandwidth saving over the stored crops with no significant accuracy loss for the WCE classifier or the val-cow-selected FaceNet.
- **Avoid 25%** for identification. If bandwidth forces it, **register cows at the same quality** as field photos (scenario `all`), which recovers 3–11 pp of Rank-1 compared with a clean gallery.
- **Training:** JPEG artefacts should become part of training augmentation. The Week 3 v2 `heavy_v2` pipeline already includes JPEG quality 50–95, but the v2 models were not tested here.

## 8. Limitations

- **Small test set:** only 36 test cows (356 query photos), so Rank-1 confidence intervals are about ±5 pp. Changes smaller than that are not significant.
- **Already-compressed photos:** the stored crops are already JPEGs, so "original" means as stored, not raw camera output. True losses from a raw photo could be slightly larger.
- **Pillow only:** one encoder with 4:2:0 subsampling was used. Phone encoders and messaging apps (e.g. WhatsApp) may resize or apply different settings.
- **One run per model:** each checkpoint was evaluated once, with no repeated seeds.

## 9. Task Division (Week 4)

| Student | Responsibility |
|---|---|
| **Student A** | JPEG compression experiments: `mpala_w4_jpeg.py`, notebook `04a_week4_jpeg_studentA.ipynb`, results, figures and this README |
| Student B | CPU vs GPU latency benchmarking and t-SNE visualisation |
| Both | Live demo notebook, final report and review of each other's pull requests |
