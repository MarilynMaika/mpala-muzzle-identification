# MPALA Week 3: Class Imbalance & Deep Embedding Learning

**Course:** DSA4050A — Deep Learning for Computer Vision
**Project:** MPALA (Muzzle Pattern Analysis & Livestock Authentication)
**Environment:** Google Colab (NVIDIA T4 GPU) & Google Drive

---

## 1. Overview & Objectives

Cattle muzzle patterns (beads and ridges) are unique, permanent biometric identifiers. Week 3 addresses class imbalance across cattle and evaluates deep metric-learning embeddings for identifying cattle the model has never seen.

The work has two parts:

**Part 1: Required Week 3 experiments (assignment brief)**

1. **Baseline (`baseline`):** ImageNet-pretrained ResNet50, fine-tuned with unweighted Cross-Entropy (CE) and basic normalisation.
2. **Weighted Cross-Entropy (`wce`):** inverse-frequency class weights $w_c = \frac{N}{C \cdot n_c}$, rescaled to mean 1.0.
3. **WCE + heavy farm augmentation (`wce_aug`):** random rotation (±15°), horizontal flip (p = 0.5), brightness/colour jitter, Gaussian blur, blackout masks and salt-and-pepper noise, as specified in the brief.
4. **FaceNet metric learning (`facenet_triplet`):** ResNet50 → 128-d L2-normalised embedding ($\lVert f(x)\rVert_2 = 1$), trained with online semi-hard → batch-hard triplet loss (margin 0.3).

**Part 2: Optimisation pass (v2, extension beyond the brief)**

A code audit of Part 1 found five bottlenecks: how the checkpoint epoch was chosen, the weak triplet-only objective, coarse backbone resolution, augmentations that damage the muzzle pattern, and classifier overfitting. Each fix was tested as a separate, labelled row so its effect can be read directly from the ablation table:

5. **Checkpoint selection on unseen validation cows (`facenet_triplet_sel`):** identical to row 4, but the saved epoch maximises validation-cow performance instead of minimising validation triplet loss.
6. **v2 classifier (`wce_aug_v2`):** square-root class weights, label smoothing 0.1, dropout 0.4, ridge-preserving `heavy_v2` augmentation, GeM pooling, last-stride-1 ResNet50 (19×19 final feature map), and a BatchNorm "neck" layer.
7. **v2 embedding (`facenet_arcface_v2`):** ArcFace (s = 30, m = 0.3, margin warm-up) + batch-hard triplet on a BatchNorm'd 128-d embedding, with the same backbone changes as row 6.
8. **Test-time augmentation (`*_tta`):** averages the embeddings of four views of each photo (original, 90% centre crop, darker, brighter). No retraining.
9. **Hybrid scoring (`fusion_*`):** $s = \alpha\cos(\text{classifier features}) + (1-\alpha)\cos(\text{128-d embedding})$, with $\alpha$ tuned on validation cows and applied once to the test cows.

> **Deviation from the brief:** `heavy_v2` disables horizontal flipping (`flip_p = 0`), because a mirrored muzzle is a different bead pattern. Row 3 (`wce_aug`) keeps flipping exactly as the brief specifies, so the required experiment is unchanged; v2 rows document the alternative.

---

## 2. Directory Layout

All Week 3 code and outputs live in `MyDrive/MPALA/MPALA_week3/`. `MPALA_week2/` (`roi_300.zip`, `roi_manifest.csv`) is read-only.

```text
MyDrive/MPALA/MPALA_week3/
├── 03_week3_imbalance_embeddings.ipynb   # Colab driver: Sections 1–11 = Part 1, Section 12 = v2
├── README_week3.md                       # this file
├── src/
│   ├── mpala_w3_train.py                 # Cfg, v2_cfg, experiment runners, evaluation, fusion, ablation table
│   ├── mpala_w3_data.py                  # Dataset, PKBatchSampler, split-hygiene checks, transforms (heavy, heavy_v2)
│   ├── mpala_w3_models.py                # ClassifierNet, FaceNetResNet50, GeM, BNNeck, ArcFace/CosFace/Proxy head, losses
│   ├── mpala_w3_eval.py                  # closed/open-set metrics, mAP, ROC-AUC, EER, CIs, TTA, plots
│   └── mpala_preprocess.py               # optional CLAHE + unsharp mask (off: roi_300 crops are already enhanced)
├── checkpoints/
│   ├── best_baseline_model.pth            # Part 1 (best epoch 6)
│   ├── best_wce_model.pth                 # Part 1 (best epoch 7)
│   ├── best_wce_aug_model.pth             # Part 1 (best epoch 17)
│   ├── best_facenet_triplet.pth           # Part 1 (best epoch 4)
│   ├── best_facenet_triplet_sel_model.pth # v2 (best epoch 10)
│   ├── best_wce_aug_v2_model.pth          # v2 (best epoch 9)
│   └── best_facenet_arcface_v2_model.pth  # v2 (best epoch 17)
├── metrics/
│   ├── <exp>_resnet50_results.json        # one per experiment, TTA re-evaluation and fusion
│   ├── <exp>_resnet50_history.csv         # per-epoch training log (trained experiments)
│   ├── fusion_*_alpha_sweep.csv           # validation-cow sweep used to choose alpha
│   ├── class_weights.csv
│   ├── week3_ablation_results.csv / .md   # full ablation table (all rows below)
│   ├── test_embeddings_128d.npz           # Part 1 FaceNet test embeddings (Week 4 t-SNE hand-off)
│   ├── test_embeddings_facenet_triplet_sel.npz
│   └── test_embeddings_facenet_arcface_v2.npz
└── figures/
    ├── class_weights.png
    ├── augmented_samples.png              # Part 1 'heavy' augmentation
    ├── augmented_samples_v2.png           # v2 'heavy_v2' augmentation
    ├── week3_ablation.png
    ├── <exp>_resnet50_curves.png          # loss / accuracy (+ val-cow rank-1) curves
    └── <exp>_resnet50_confusion_*.png     # closed-set and open-set confusion matrices
```

Every `.npz` file has the keys `embeddings`, `animal_id`, `label`, `role` and `path`.

---

## 3. Data & Evaluation Protocol

| Split | Cattle | Images | Use |
|---|---|---|---|
| train | 170 | 3,299 | `fit` 2,641 (training) + `holdout` 658 (last ~20% of each cow's photos, never trained on) |
| val | 36 | 683 | unseen cows; gallery 331 / query 352; **checkpoint selection (v2)** |
| test | 36 | 689 | unseen cows; gallery 333 / query 356; **reported once at the end** |

- **Split hygiene:** `assert_split_hygiene` verifies zero `animal_id` overlap across train/val/test and agreement with `roi_manifest.csv` (242 animals).
- **Burst photos:** gallery/query and fit/holdout are contiguous blocks in filename order, so near-duplicate burst shots stay on the same side.
- **Closed-set:** classify the held-out photos of the 170 training cows (classifier logits, ArcFace logits, or nearest fit photo for embedding models).
- **Open-set:** each query photo of an unseen cow is matched to gallery photos by cosine similarity. A cow's score is its best-matching gallery photo. Reports Rank-1/5, image-level mAP and macro-F1.
- **Verification:** all same-cow vs different-cow photo pairs (8,365 positive / 228,651 negative on test): ROC-AUC, EER and TAR at FAR = 1%.
- **Confidence intervals:** 95% Wilson intervals over query photos (open-set, n = 356) or held-out photos (closed-set, n = 658). With 36 test cows a rank-1 interval is about ±5 points.

### Checkpoint selection

| Rows | Criterion | Consequence |
|---|---|---|
| Part 1 classifiers (1–3) | lowest unweighted CE on the **held-out photos** | The same photos are then reported as closed-set Top-1, so Part 1 closed-set scores are **slightly optimistic**. |
| Part 1 FaceNet (4) | lowest batch-hard triplet loss on validation cows | This loss barely moved (0.66–0.75) while validation rank-1 rose from 0.43 to 0.70, so it stopped at epoch 4. |
| All v2 rows | `val_combo` = mean of rank-1, mAP and (1 − EER) on **validation cows** | Held-out photos are used only for reporting and test cows only once. |

---

## 4. Code Architecture

```text
03_week3_imbalance_embeddings.ipynb
 └── mpala_w3_train.py   Cfg, v2_cfg, prepare_context, run_classifier_experiment, run_triplet_experiment,
      │                  run_embedding_experiment, evaluate_checkpoint (TTA), run_fusion_experiment,
      │                  load_checkpoint, build_ablation
      ├── mpala_w3_data.py    MuzzleROIDataset, PKBatchSampler, assert_split_hygiene, make_fit_holdout,
      │    │                  make_gallery_query, compute_class_weights, build_transforms('eval'|'basic'|'heavy'|'heavy_v2')
      │    └── mpala_preprocess.py   MuzzlePreprocess (optional, cfg.apply_clahe)
      ├── mpala_w3_models.py  ClassifierNet, FaceNetResNet50, GeM, MarginHead (ArcFace/CosFace/Proxy-Anchor),
      │                       triplet_loss, multi_similarity_loss
      └── mpala_w3_eval.py    extract (+TTA), retrieval_scores, classification_metrics, open_set_eval (+mAP),
                              verification_metrics, wilson_ci, fuse_features, plotting helpers
```

**Backward compatibility:** the default `Cfg()` keeps every Part 1 setting, and Part 1 checkpoints load unchanged. All v2 behaviour is opt-in through `v2_cfg()`.

### Key hyper-parameters

| Setting | Part 1 (`Cfg`) | v2 (`v2_cfg`) |
|---|---|---|
| Backbone | ResNet50 (ImageNet V2), avg pool, stride 32 | ResNet50, GeM pool, last stride 1 |
| Optimiser | AdamW, lr 1e-4 backbone / 1e-3 head, wd 1e-2, 1 warm-up epoch + cosine | same |
| Classifier epochs / patience | 30 / 8 | 40 / 10 |
| Class weights | inverse frequency (power 1.0), range 0.24–3.86 | square-root (power 0.5) |
| Label smoothing / dropout | 0 / 0.3 | 0.1 / 0.4 |
| Classifier neck | none | BNNeck (retrieval uses the BN output) |
| Augmentation | `heavy` (incl. flip p = 0.5) | `heavy_v2` (no flip, random crop/scale, ±10° with mean fill, 1 blackout, light blur, JPEG q 50–95) |
| Embedding | 128-d, triplet m = 0.3, P = 16 × K = 4, 3 semi-hard epochs, 40 epochs | 128-d + BN, ArcFace (s 30, m 0.3, 3-epoch margin warm-up) + triplet, 60 epochs |
| Selection | validation loss | `val_combo` on validation cows |

### Dependencies

- **Compute:** Colab T4 GPU, mixed precision (`torch.autocast` + `torch.amp.GradScaler`), seed 42. Runs are seeded but not bit-for-bit deterministic on GPU.
- **Libraries:** `torch`, `torchvision` (≥ 0.20 for the JPEG augmentation, which is skipped on older versions), `numpy`, `pandas`, `scikit-learn` (F1, ROC-AUC), `matplotlib`, `tqdm`, `Pillow`.

---

## 5. How to Run & How Results Are Saved

1. Copy the four `mpala_w3_*.py` files and `mpala_preprocess.py` into `MPALA_week3/src/`.
2. In Colab, select a T4 GPU and use **Runtime → Restart session** after replacing any `.py` file.
3. Run the notebook top to bottom:
   - Sections 1–3: setup, unzip and split check.
   - Sections 4–10: Part 1.
   - Section 12: v2.
   - Section 11 (VGG16_BN) is optional and commented out.
4. **Resume:** each experiment writes `metrics/<exp>_resnet50_results.json` when it finishes. With `cfg.resume = True`, re-running skips any experiment whose results file exists. To retrain an experiment, delete **both** its results file and its checkpoint.
5. **Out of memory on the T4** (last-stride-1 runs): use `v2_cfg(P=12, batch_size=24)`.
6. **Harmless warnings:** on Python 3.13, PyTorch's DataLoader can print `AssertionError: can only test a child process`. `mpala_w3_data.py` filters this message; it does not affect training.

Inputs are unzipped to Colab's local SSD (`/content/data/roi_300/`) for fast loading. All outputs are written directly to Drive so they persist across sessions.

---

## 6. Results

All rows use ResNet50. "Selection" is how the checkpoint epoch was chosen (Section 3).

### A. Open-set: unseen test cows (36 cows, 356 query photos)

| # | Experiment | Rank-1 | Rank-1 95% CI | Rank-5 | mAP | Macro-F1 | ROC-AUC | EER ↓ | TAR@FAR1% | Selection |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | Baseline (CE) | 66.6% | 61.5–71.3 | 84.6% | – | 65.7% | 87.3% | 20.8% | 38.1% | val loss |
| 2 | + Weighted CE | 66.0% | 60.9–70.7 | 86.2% | – | 65.1% | 86.9% | 21.1% | 38.9% | val loss |
| 3 | + WCE + heavy aug | 67.4% | 62.4–72.1 | 81.2% | – | 67.6% | 87.7% | 20.3% | 41.8% | val loss |
| 4 | FaceNet + Triplet (128-d) | 61.0% | 55.8–65.9 | 80.6% | – | 62.1% | 89.5% | 18.9% | 32.9% | val loss |
| | *Optimisation pass* | | | | | | | | | |
| 3+ | Row 3 + TTA | 68.5% | 63.5–73.1 | 82.9% | 54.7% | 68.8% | 87.7% | 20.3% | 41.7% | val loss |
| 4+ | Row 4 + TTA | 61.5% | 56.4–66.4 | 81.7% | 48.9% | 62.3% | 89.9% | 18.5% | 33.9% | val loss |
| F1 | Fusion: row 3 + row 4 (α = 0.7) | 68.3% | 63.3–72.9 | 83.1% | 55.1% | 68.6% | 90.1% | 18.1% | 41.5% | val cows |
| 5 | FaceNet Triplet, val-cow selection | 64.0% | 58.9–68.9 | 84.0% | 52.0% | 65.4% | **91.6%** | **16.7%** | 35.9% | val cows |
| 6 | v2 classifier | **68.8%** | 63.8–73.4 | 86.0% | 53.0% | **69.7%** | 85.9% | 22.9% | 41.5% | val cows |
| 6+ | v2 classifier + TTA | **68.8%** | 63.8–73.4 | **87.9%** | 53.9% | 69.5% | 86.5% | 22.5% | 42.4% | val cows |
| 7 | v2 ArcFace + Triplet (128-d) | 64.9% | 59.8–69.7 | 82.3% | 52.9% | 65.6% | 86.7% | 21.7% | 43.9% | val cows |
| 7+ | v2 ArcFace + Triplet + TTA | 65.7% | 60.7–70.5 | 82.6% | 54.0% | 66.3% | 86.9% | 21.5% | 45.0% | val cows |
| F2 | Fusion: row 6 + row 7 | 66.9% | 61.8–71.5 | 87.1% | 56.1% | 67.3% | 88.1% | 20.5% | 46.6% | val cows |
| F2+ | Fusion: row 6 + row 7 + TTA (α = 0.4) | 67.7% | 62.7–72.3 | 86.8% | **56.6%** | 68.0% | 88.2% | 20.0% | **47.3%** | val cows |

Open-set minority accuracy (test cows with fewer than 10 photos: 5 cows, 19 query photos) is 100% for every row except row 4 and 4+ (94.7%). It is too small a sample to compare rows. mAP was added in v2, so the original rows 1–4 show "–".

### B. Closed-set: 170 seen cows, 658 held-out photos

| # | Experiment | Top-1 | Top-1 95% CI | Top-5 | Macro-F1 | Scoring | Best epoch |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| 1 | Baseline (CE) | 74.9% | 71.5–78.1 | 86.9% | 78.8% | logits | 6 |
| 2 | + Weighted CE | 74.6% | 71.2–77.8 | 87.2% | 78.7% | logits | 7 |
| 3 | + WCE + heavy aug | 79.0%* | 75.8–82.0 | 90.0% | 82.3% | logits | 17 |
| 4 | FaceNet + Triplet (128-d) | 69.0% | 65.4–72.4 | 79.8% | 73.8% | nearest fit photo | 4 |
| | *Optimisation pass* | | | | | | |
| 3+ | Row 3 + TTA | 78.4%* | 75.1–81.4 | 89.8% | 82.0% | logits | 17 |
| 4+ | Row 4 + TTA | 69.0% | 65.4–72.4 | 81.6% | 73.4% | nearest fit photo | 4 |
| F1 | Fusion: row 3 + row 4 | 76.1% | 72.7–79.2 | 88.0% | 79.9% | nearest fit photo | – |
| 5 | FaceNet Triplet, val-cow selection | 74.3% | 70.8–77.5 | 89.4% | 79.6% | nearest fit photo | 10 |
| 6 | v2 classifier | 76.3% | 72.9–79.4 | 86.8% | 78.2% | logits | 9 |
| 6+ | v2 classifier + TTA | 76.3% | 72.9–79.4 | 87.2% | 78.6% | logits | 9 |
| 7 | v2 ArcFace + Triplet | 82.1% | 79.0–84.8 | 90.7% | 82.9% | ArcFace logits | 17 |
| 7+ | v2 ArcFace + Triplet + TTA | 82.7% | 79.6–85.4 | 90.7% | 84.4% | ArcFace logits | 17 |
| F2 | Fusion: row 6 + row 7 | 84.7% | 81.7–87.2 | 91.2% | 86.3% | nearest fit photo | – |
| F2+ | Fusion: row 6 + row 7 + TTA | **85.0%** | 82.0–87.5 | **91.3%** | **86.4%** | nearest fit photo | – |

\* Optimistic: the checkpoint epoch was chosen on these same held-out photos.

Closed-set minority accuracy (cows with fewer than 5 fit images) is 100% for every row, but it rests on only **3 photos**, so it is not informative.

---

## 7. Key Findings

1. **Weighted CE had no measurable effect (rows 1 vs 2)** because the imbalance is mild: 3–49 fit photos per cow (median 13), weights 0.24–3.86, and only 3 cows below the 5-photo minority threshold. Both models followed the same learning curve, so the data do not show that WCE caused overfitting to minority cows.

2. **Heavy augmentation helped closed-set accuracy, not open-set (rows 2 vs 3).** Closed-set Top-1 rose 74.6% → 79.0% (+4.4 pp, partly optimistic; see Section 3). Open-set Rank-1 moved only 66.0% → 67.4%, which is within the confidence interval.

3. **Checkpoint selection mattered most for verification (rows 4 vs 5).** Choosing the FaceNet epoch on validation cows instead of validation triplet loss gave:
   - Rank-1 61.0% → 64.0%
   - closed-set Top-1 69.0% → 74.3%
   - the **best verification of any model**: ROC-AUC 91.6%, EER 16.7%

   The test gain (+3 pp) is smaller than the validation gap seen during training (~+10 pp). Rank-1 measured on 36 validation cows is itself noisy.

4. **ArcFace fitted the 170 training cows better but did not generalise better to new cows (row 7).** It is the strongest single model on the closed set (82.1%, 82.7% with TTA), but its open-set EER (21.7%) is worse than triplet-only FaceNet (16.7%). With only 170 training identities, per-cow proxy losses learn the training cows faster than they learn transferable features.

5. **The v2 classifier gave the highest single-model open-set Rank-1 (68.8%, Rank-5 87.9% with TTA)**, but its EER worsened to 22.9%. Its closed-set 76.3% is honestly measured, unlike row 3's optimistic 79.0%.

6. **Fusion gave the best overall closed-set results.** Blending v2 classifier and ArcFace scores (F2+) reached the best closed-set Top-1 (85.0%; interval 82.0–87.5 vs row 3's 75.8–82.0), the best mAP (56.6%) and the best TAR@FAR1% (47.3%). Fusing the original Part 1 models (F1) needs no retraining: Rank-1 68.3%, EER 18.1%.

7. **Test-time augmentation gives small but consistent gains** (+0 to +1.1 pp Rank-1, +0.1 to +1.5 pp mAP) at 4× inference cost and no retraining.

8. **Overall open-set limit:** every model's test Rank-1 lies between 61% and 69% with overlapping 95% intervals. No change can be claimed to significantly improve identification of unseen cows on 36 test cattle. Validation scores also run higher than test (e.g. F2+: 73.9% val vs 67.7% test), a sign of selection on a small validation set. Larger val/test splits or repeated seeds would be needed to separate these methods.

### Recommended models for Week 4

| Purpose | Model |
|---|---|
| t-SNE of 128-d embeddings | `test_embeddings_128d.npz` (required FaceNet), plus `test_embeddings_facenet_triplet_sel.npz` (best verification) for comparison |
| Verification / unseen-cow matching | `best_facenet_triplet_sel_model.pth` (lowest EER) |
| Identifying the 170 enrolled cows | fusion of `best_wce_aug_v2_model.pth` + `best_facenet_arcface_v2_model.pth` (α = 0.4, with TTA) |
| JPEG-compression and latency tests | `best_wce_aug_model.pth` and `best_facenet_triplet.pth` (required models) |

---

## 8. Task Division

| Component | Student A | Student B |
|---|---|---|
| Week 3 (brief) | Weighted Cross-Entropy loss and class-weight vector | Heavy augmentation pipeline; Triplet Loss / FaceNet setup |
| Optimisation pass (v2) | *to be filled in* | *to be filled in* |
