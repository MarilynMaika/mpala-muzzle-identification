# Week 4 summary: Robustness and latency

Notebooks: `04a_mpala_week4_jpeg.ipynb` (Part A, JPEG compression) · `04b_mpala_week4_latency_tsne.ipynb` (Part B, latency, t-SNE and data check) · Full write-up: Week 4 README · Figures: [`figures/week4/`](figures/week4/)

## Brief requirements and where they are met

| Requirement | Where | Status |
|---|---|---|
| Lossy JPEG compression experiments (100%, 50%, 25% quality) | Part A §6 | ✅ |
| CPU vs GPU inference latency benchmarks (ms/image) | Part B §6 | ✅ |
| t-SNE embedding cluster visualisations | Part B §7 | ✅ |
| *(extra)* Check for crops that are not muzzles | Part B §4 and §8 | ✅ |

No model was retrained: both parts re-evaluate the Week 3 checkpoints and embeddings. Both notebooks first reproduce the Week 3 results exactly (**PASS**), so the pipeline is unchanged.

## Part A: JPEG compression

Each 300 × 300 test crop is re-saved at quality 100, 50 or 25 (Pillow, 4:2:0 chroma subsampling, as phones do) before preprocessing. The main scenario, `query_only`, keeps the registration (gallery) photos clean and compresses the field (query) photos.

| Quality | Crop size | WCE + heavy aug Rank-1 | FaceNet row 4 Rank-1 | FaceNet row 5 Rank-1 | FaceNet row 5 EER |
|---|---|---|---|---|---|
| original | 48.6 KB | 67.4% | 61.0% | 64.0% | 16.7% |
| 100% | 80.0 KB | 68.0% | 61.2% | 64.3% | 16.6% |
| 50% | **16.3 KB** | **68.0%** | 53.9% | **60.7%** | **16.5%** |
| 25% | 11.0 KB | 61.0% | **43.5%** | 51.1% | 17.7% |

![JPEG degradation](figures/week4/week4_jpeg_degradation.png)

- **Quality 50 is the sweet spot:** files are a third of their stored size, the WCE classifier loses nothing, and the val-cow-selected FaceNet loses 3.4 pp Rank-1 (inside its interval) with no change in EER.
- **Quality 25 causes significant losses:** FaceNet row 4 falls 17.4 pp, and row 5 falls 12.9 pp (intervals no longer overlap). Blocky 8 × 8 artefacts erase the fine bead texture.
- **Verification is much more robust than identification:** EER rises by at most 3.2 pp even at 25%.
- **Matching quality matters:** at 25%, compressing the gallery too gives *better* Rank-1 than compressing only the queries (e.g. 60.1% vs 51.1% for row 5). A clean gallery against compressed queries creates a mismatch.

![JPEG examples](figures/week4/week4_jpeg_examples.png)

## Part B: CPU vs GPU latency

Median milliseconds per image after warm-up, on 64 real test crops (Colab: Tesla T4 GPU; Intel Xeon CPU with one PyTorch thread).

| Model | CPU, batch 1 | GPU fp32, batch 1 | GPU speed-up | GPU fp16, batch 32 |
|---|---|---|---|---|
| WCE + heavy aug (row 3) | 203.9 ms | 6.9 ms | 29× | 2.6 ms (379 img/s) |
| FaceNet triplet (row 4) | 202.3 ms | 7.1 ms | 28× | 2.7 ms (370 img/s) |
| FaceNet, val-cow selection (row 5) | 205.6 ms | 7.3 ms | 28× | 2.8 ms (360 img/s) |
| v2 classifier (row 6) | 375.8 ms | 9.9 ms | 38× | 3.8 ms (262 img/s) |
| v2 ArcFace + triplet (row 7) | 272.9 ms | 10.2 ms | 27× | 3.9 ms (256 img/s) |

![Latency](figures/week4/week4_latency.png)

**From a 12 MP phone photo to an identity:**

| Step | CPU | GPU |
|---|---|---|
| Decode the photo | 195 ms | 195 ms |
| YOLO muzzle detection | 89 ms | 8 ms |
| Crop + CLAHE + unsharp mask, Week 3 preprocessing | 19 ms | 19 ms |
| Recognition (FaceNet row 5) | 206 ms | 7 ms |
| **Total** | **0.51 s** | **0.23 s** |

- **The GPU is about 30× faster per photo**, but **0.5 s on a CPU alone** is fast enough for field use on a laptop with no graphics card.
- **fp16 only pays off in batches** (about 380 photos per second at batch 32, useful for registering a herd). For one photo it is slightly slower than fp32.
- The **v2 models are 1.3–1.8× slower on the CPU**, because their last-stride-1 backbone does more work.
- With a GPU, **decoding the photo is 85% of the time**, so resizing photos on the phone would help more than a faster model.
- Each model is about 95 MB and loads in about 0.5 s.

## Part B: t-SNE of the embeddings

689 photos of the 36 unseen test cows; the 10 cows with the most photos in colour. Cluster quality is measured in the full 128-d space.

| Model | Silhouette | 1-NN accuracy | Similarity, same cow | Similarity, different cows |
|---|---|---|---|---|
| FaceNet triplet (row 4) | 0.126 | 91.7% | 0.66 | 0.22 |
| FaceNet, val-cow selection (row 5) | 0.167 | 92.7% | 0.61 | **0.11** |
| v2 ArcFace + triplet (row 7) | **0.177** | **94.6%** | 0.36 | **0.05** |

![t-SNE](figures/week4/week4_tsne.png)

- **Clusters form but overlap:** silhouette scores are low (0.13–0.18), matching the moderate 61–65% Rank-1. The models rank in the same order as in Week 3.
- **Most cows split into two or three islands**, probably separate photo sessions or angles. Some cows overlap in every model (L21, L29 and L30; 002 and 021).
- **Row 5's gain comes from pushing different cows apart:** different-cow similarity halves (0.22 → 0.11), which explains its best-in-class EER.
- **1-NN accuracy (92–95%) overstates performance**, because a photo can match its own burst twin. The Week 3 Rank-1 protocol prevents this.

![t-SNE thumbnails](figures/week4/week4_tsne_thumbnails.png)

## Part B: data check

All 4,671 crops were scored for strong blue, green or purple colour, and the top crops were reviewed by eye. Of 71 flagged crops, **7 are not muzzles**: six paint ID marks (M49, M57, M86, M92, M96, M97) and a strip of fur (017). The rest are real muzzles that look blue after CLAHE. Removing the flagged test photos changes Rank-1 by at most **0.3 pp**, so the **Week 3 results stand**. The check also found two tag typos: `0656` (should be `066`) and `MM105` (should be `M105`).

![Paint check](figures/week4/week4_paint_check_top48.png)

## Recommendations
- **Upload photos at JPEG quality ≈ 50:** a 3× bandwidth saving with no significant accuracy loss. **Avoid 25%**; if it can't be avoided, register cows at the same quality.
- **A CPU-only laptop is enough** for one-at-a-time identification. Use a GPU with fp16 batches for bulk registration.
- **Best all-round model: the val-cow-selected FaceNet (row 5):** fast on a CPU, the best verification (EER 16.7%) and robust at quality 50.
- **Fix the data in Roboflow:** remove the 7 non-muzzle crops, correct the two tags, and photograph painted IDs separately from the muzzle photos.

## Limitations
- Only **36 test cows**, so Rank-1 intervals are about ±5 pp.
- CPU timings use Colab's single-thread CPU (pessimistic), and decode time was measured on a synthetic photo.
- t-SNE distances between clusters carry little meaning; conclusions rest on the 128-d scores.
- Each model was evaluated once, with no repeated seeds.
