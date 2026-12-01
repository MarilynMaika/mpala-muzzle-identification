# Week 3 summary: Class imbalance and deep embeddings

Notebook: `03_week3_imbalance_embeddings.ipynb` · Full write-up: Week 3 README · Figures: [`figures/week3/`](figures/week3/)

## Brief requirements and where they are met

| Requirement | Where | Status |
|---|---|---|
| Weighted Cross-Entropy (WCE) loss and class-weight vector | Notebook §4 and §7; `metrics/class_weights.csv` | ✅ |
| ResNet50 backbone | All experiments (ImageNet-pretrained) | ✅ |
| Heavy augmentation: blackout, noise, blur, colour jitter (+ rotation, flip) | Notebook §5 and §8 | ✅ |
| Triplet loss / FaceNet setup (128-d embedding) | Notebook §9 | ✅ |
| Comparative ablation table | Notebook §10 and §12 | ✅ |

## Setup
- **Data:** the 4,671 YOLO ROI crops from Week 2, with the same animal-disjoint split. Each training cow's photos are divided into **fit** (2,641, used for training) and **held-out** (658, never trained on).
- **Two evaluations:**
  - **Closed-set:** recognise the 170 training cows on their held-out photos.
  - **Open-set:** recognise the **36 unseen test cows** by matching 356 query photos against 333 gallery photos (cosine similarity).
  - Verification (same cow or not) is scored on 8,365 same-cow and 228,651 different-cow pairs.
- **Burst photos** are kept on one side of every gallery/query and fit/held-out split, so near-identical twins can't inflate the scores.
- **Training:** AdamW (backbone lr 1e-4, head 1e-3), 1 warm-up epoch + cosine decay, mixed precision on a T4 GPU, seed 42.

## Class weights
- **170 training cows** with 3–49 fit photos each (median 13).
- WCE weights `w_c = N / (C · n_c)`, rescaled to mean 1.0: range **0.24–3.86**.
- Only **3 cows** fall below the 5-photo minority threshold, so the imbalance is mild.

## Heavy augmentation
Random rotation (±15°), horizontal flip (p = 0.5), brightness/colour jitter, Gaussian blur, **blackout masks** and **salt-and-pepper noise**, applied to training photos only. The bead and ridge pattern stays recognisable. The v2 pass adds a ridge-preserving variant, `heavy_v2`, which drops flipping (a mirrored muzzle is a different pattern) and adds JPEG artefacts.

![Heavy augmentation](figures/week3/augmented_samples.png)

The preview also exposed a data problem: one crop of cow **M96** (row 3 of the grid) is a **blue paint ID mark**, not a muzzle. The Week 4 data check traces this to six paint-mark photos across the dataset.

## Results

| # | Experiment | Open-set Rank-1 (95% CI) | EER ↓ | ROC-AUC | Closed-set Top-1 |
|---|---|---|---|---|---|
| 1 | Baseline (CE) | 66.6% (61.5–71.3) | 20.8% | 87.3% | 74.9% |
| 2 | + Weighted CE | 66.0% (60.9–70.7) | 21.1% | 86.9% | 74.6% |
| 3 | + WCE + heavy aug | 67.4% (62.4–72.1) | 20.3% | 87.7% | 79.0%* |
| 4 | FaceNet + triplet (128-d) | 61.0% (55.8–65.9) | 18.9% | 89.5% | 69.0% |
| | *Optimisation pass (v2)* | | | | |
| 5 | FaceNet, checkpoint chosen on val cows | 64.0% (58.9–68.9) | **16.7%** | **91.6%** | 74.3% |
| 6 | v2 classifier | **68.8%** (63.8–73.4) | 22.9% | 85.9% | 76.3% |
| 7 | v2 ArcFace + triplet | 64.9% (59.8–69.7) | 21.7% | 86.7% | 82.1% |
| F2+ | Fusion of 6 + 7, with test-time augmentation | 67.7% (62.7–72.3) | 20.0% | 88.2% | **85.0%** |

\* Slightly optimistic: the checkpoint epoch was chosen on the same held-out photos.

![Key results](figures/week3/week3_key_results.png)

## Key findings
1. **Weighted CE had no measurable effect** (rows 1 vs 2), because the imbalance is mild: only 3 cows have fewer than 5 fit photos.
2. **Heavy augmentation helped the closed set, not the open set** (rows 2 vs 3): Top-1 74.6% → 79.0% (partly optimistic), Rank-1 66.0% → 67.4% (inside the interval).
3. **Choosing the FaceNet checkpoint on validation cows mattered most for verification** (rows 4 vs 5): Rank-1 61.0% → 64.0%, and the **lowest error of any model** (EER 16.7%, ROC-AUC 91.6%).
4. **ArcFace fits the training cows best but doesn't generalise better** (row 7): it is the strongest single model on the closed set (82.1%), but its open-set EER (21.7%) is worse than triplet-only FaceNet.
5. **Fusion gives the best closed-set results** (F2+: 85.0% Top-1, best mAP 56.6% and best TAR@FAR1% 47.3%).
6. **No method significantly improves identification of unseen cows.** Every model's Rank-1 lies between 61% and 69% with overlapping 95% intervals (see the chart). With only 36 test cows, larger test sets or repeated seeds would be needed to separate the methods.

## Implications for Week 4
- **Models carried forward:**
  - the brief's required models (row 3 WCE + heavy aug, row 4 FaceNet triplet);
  - the best verification model (row 5).
  All three go into the JPEG and latency tests; rows 4, 5 and 7's test embeddings go into t-SNE.
- **Gaps from Week 2:** VGG16_BN is supported by the code (§11) but has not been run, and the classifiers stop early (best epochs 6–17), so their curves span fewer than 30 epochs.
