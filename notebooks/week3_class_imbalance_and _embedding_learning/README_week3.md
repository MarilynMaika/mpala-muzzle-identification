# Week 3: Class imbalance and deep embedding learning

Notebook: `notebooks/week3_imbalance_embeddings/03_week3_imbalance_metric.ipynb` · Package: `src/mpala_week3/`

## How to run (Colab, T4 GPU)
1. Copy the repository's `src/` folder (with `mpala_week3/` inside) to `MyDrive/MPALA/src/`, or clone the repo to `/content/MPALA`.
2. Open the notebook in Colab → *Runtime → Change runtime type → T4 GPU* → *Run all*.
3. Optional first: set `QUICK_TEST = True` in the config cell. This runs every experiment for 2 short epochs into `MPALA_week3/_smoke_test/` so you can check the whole notebook in a few minutes.

Inputs come from `MyDrive/MPALA/MPALA_week2/` (read only). Outputs go to `MyDrive/MPALA/MPALA_week3/{checkpoints,figures,metrics}/`. If Colab disconnects, *Run all* again: finished runs are reused (`checkpoints/<name>_DONE`), and an interrupted run resumes from `checkpoints/last_<name>.pth`. Expect roughly 2–2.5 hours for all four runs (an estimate, not yet measured on a T4).

## Package layout
| File | Contents |
|---|---|
| `config.py` | `Config` dataclass (all settings) and the four `EXPERIMENTS` |
| `data.py` | manifest loading, split-hygiene assertion, burst-twin groups (dHash), evaluation roles, RAM cache, `MuzzleROIDataset`, `PKSampler` |
| `augment.py` | `torchvision.transforms.v2` pipelines, `CoarseDropout`, `SaltPepper`, augmented sample grid |
| `models.py` | `MuzzleClassifier` (ResNet50 / VGG16_BN + 512-d neck + FC head), `FaceNetEmbedder` (128-d, L2-normalised) |
| `losses.py` | WCE `class_weights` (mean = 1), batch-hard / semi-hard mining + `nn.TripletMarginLoss(margin=0.3)` |
| `evaluate.py` | closed-set and gallery/query metrics: top-k, macro F1, minority accuracy, mAP, ROC-AUC, EER |
| `engine.py` | `prepare_data`, `run_experiment` (AMP training, resume, early stopping, checkpoints, figures, embeddings) |
| `report.py` | curves, confusion matrix, ROC, ablation table (CSV + Markdown) and bar chart |

## Decisions to add to `docs/decisions.md`
| # | Decision | Why | Trade-off |
|---|---|---|---|
| 15 | **Test accuracy = gallery/query identification** of the unseen test cows (rank-1 = Top-1) | The test cows never appear in training, so a softmax classifier has no output for them; enrol about half of each cow's photos, then identify the rest by cosine nearest neighbour | Not a classic softmax accuracy; the protocol has to be explained |
| 16 | **Hold out about 15% of each train cow's photos** (closed-set) | WCE targets accuracy on rare *seen* cows, so we need held-out photos of those cows; also gives the classifiers a meaningful validation loss | Slightly fewer training photos (same for every run) |
| 17 | **Burst twins kept on one side** of every fit/holdout and gallery/query cut (dHash ≤ 6 bits) | Week 1 found 7.2% near-duplicates; a twin on each side would inflate scores | Some cows give fewer held-out photos |
| 18 | **Checkpoint chosen on unseen validation cows** (rank-1), same rule for all four runs | It matches deployment (new animals); the test cows are used only once | The chosen epoch may not have the lowest validation loss |
| 19 | **Baseline re-trained in Week 3** under the same protocol | Like-for-like "before" number (same holdout, schedule, seed) | About 30 extra GPU minutes |
| 20 | **WCE weights normalised to mean 1.0**; `wce_power` 1.0 (0.5 = smoothed) | Only the balance between cows changes, not the loss scale or effective learning rate | none |
| 21 | **Each ablation row changes one thing** (loss, then augmentation); no augmentation in the baseline and WCE runs | Clean attribution of each gain | Baseline may overfit more than a lightly augmented one would |
| 22 | **Semi-hard triplet mining** by default (batch-hard optional) | In tests, batch-hard collapsed all embeddings to one point; semi-hard (FaceNet) did not | Slower convergence than batch-hard when it works |
| 23 | **Horizontal flip kept** (brief) | Camera on either side of the animal | A mirrored muzzle is not a real pattern of that cow; try `hflip_p=0` as an ablation |

## Minority definition
A "minority" cow has fewer than 5 images available to the model: **training photos** for seen cows (closed-set column) and **enrolled gallery photos** for test cows (open-set column). Change it with `cfg.minority_max_images`.
