## The problem

Knowing **exactly which cow is which** matters in every part of livestock keeping: proving ownership, keeping health and vaccination records, breeding, sales, and insurance. When a cow is misidentified, the consequences reach the people involved: **disputes over ownership**, wrong treatment or breeding records, failed insurance claims, and difficulty tracing stolen or strayed animals.

Today, cattle are identified mainly by **marking the animal's body**:
- **At MPALA**, cattle are identified by **ear notching**: sharp objects cut permanent split patterns into the ears, and the patterns encode the **year and month** of birth. These marks identify a *group* of cows born at the same time, not a single animal.
- **Elsewhere**, other invasive methods are common: **hot-iron or freeze branding**, **ear tags** pierced through the ear, and **tattoos**.

These methods are **invasive**: they cause pain, stress and a risk of infection. They are often **not unique**: many cows share the same notch pattern or brand. They can also be **lost, altered or tampered with**: tags fall out, and marks can be changed.

## Our approach

A cow's **muzzle** (the bare skin of the nose) carries a pattern of **beads and ridges that is unique to each animal and stays the same for life**, much like a human fingerprint. It cannot be lost, removed or copied onto another cow, and reading it needs only a **photo taken with a phone**: no cutting, no burning, and no contact beyond holding the animal still.

This project builds a **non-invasive, deep-learning identification system** that **uniquely identifies each cow** from a photo of its muzzle, to reduce the conflicts and losses caused by misidentification. Rather than a fixed classifier that only knows the cows it was trained on, the system turns each muzzle into a numeric **fingerprint**. As a result it can:
- **recognise cows it was never trained on;**
- **register new cows in seconds, without retraining;**
- **flag cows that are not in the registry**, and offer to register them.
  
 Photos come from cattle at **MPALA RESEARCH CENTER** in Kenya and were collected and annotated by the Deep Learning for Computer Vision FS2026 Class.


---

## At a glance

| | |
|---|---|
| **Dataset** | 4,994 field photos of 244 cows; 242 cows and 4,671 muzzle crops used after cleaning |
| **Split** | 170 / 36 / 36 cows (train / validation / test), **no cow in more than one split** |
| **Muzzle detector** | YOLOv8n: mAP@0.5 **0.92** on unseen cows |
| **Best identification** | **64–69% Rank-1** among 36 unseen cows (84–88% within the top 5) |
| **Best verification** | **EER 16.7%** (FaceNet triplet, checkpoint chosen on validation cows) |
| **Speed** | about **0.5 s per photo on a CPU**, 0.23 s with a GPU |
| **Demo** | Gradio app: check a cow against a herd, register new cows in seconds, verify a claimed ID |

---

## Pipeline

```mermaid
flowchart LR
    A[Field photo] --> B[YOLOv8<br/>finds the muzzle]
    B --> C[Crop + CLAHE +<br/>unsharp mask<br/>300 x 300]
    C --> D[ResNet50 FaceNet<br/>128-number fingerprint]
    D --> E{Compare with<br/>registered cows}
    E -->|close match| F[Identified: cow X]
    E -->|in between| G[Uncertain:<br/>person confirms]
    E -->|no close match| H[Not registered:<br/>offer to register]
```

The model never needs to know a cow in advance. It turns each muzzle photo into a **fingerprint** (128 numbers) and was trained so that photos of the same cow get similar fingerprints. **Registering** a cow means storing the fingerprints of a few photos; **identifying** a photo means finding the most similar stored fingerprint.

---

## Week by week

### Week 1: Data, field protocol and EDA
**Notebooks:** [`00_roboflow_export_and_split`](notebooks/week0_export/00_roboflow_export_and_split.ipynb), [`01_week1_eda`](notebooks/week1_eda/01_week1_eda.ipynb) · **Details:** [Week 1 README](notebooks/week1_eda/README.md)

- Exported 4,994 annotated photos from Roboflow and **recovered each photo's cow ID** from Roboflow tags or filenames (all photos matched, 244 cows).
- Built an **animal-disjoint 70 / 15 / 15 split** with automatic leakage checks, and a PyTorch `Dataset` over per-cow folders.
- **EDA findings:**
  - moderate class imbalance (2–62 photos per cow, median 15);
  - photos taken in morning and afternoon light only, as the field protocol planned;
  - two kinds of device (24 MP camera and 12 MP phones);
  - **570 photos never annotated**;
  - 7% near-duplicate burst photos.

### Week 2: Preprocessing, muzzle detection and baselines
**Notebooks:** [`02a_step1_preprocessing`](notebooks/week2_preprocessing_detection/02a_step1_preprocessing.ipynb), [`02b_step2_yolo_roi`](notebooks/week2_preprocessing_detection/02b_step2_yolo_roi.ipynb) · **Details:** [Week 2 README](notebooks/week2_preprocessing_detection/README.md)

- A reusable preprocessing module ([`src/mpala_preprocess.py`](src/mpala_preprocess.py)): **CLAHE** (clip 2.0) + **unsharp mask**. It more than doubles local contrast (2.42×) while keeping detail loss under 4%; the settings were chosen with measurements.
- A **YOLOv8 muzzle detector**, trained on training cows only. On unseen cows it reaches **mAP@0.5 0.923** and **93.9%** of boxes overlap the hand-drawn box by at least 50%.
- Every photo was cropped automatically to a **300 × 300 ROI** (4,671 crops), recovering 268 of the 570 unannotated photos.
- ResNet50 transfer-learning baseline (run with Week 3): **66.6% Rank-1** on unseen cows.

![YOLO ROI samples](reports/figures/week2_step2/04_roi_samples.png)

### Week 3: Class imbalance and deep embeddings
**Notebook:** `03_week3_imbalance_embeddings` · **Details:** Week 3 README, [`reports/week3_summary.md`](reports/week3_summary.md)

- **Weighted Cross-Entropy** (weights 0.24–3.86): no measurable gain, because the imbalance is mild.
- **Heavy augmentation** (rotation, flip, colour jitter, blur, blackout, noise): helped seen cows (closed-set 74.6% → 79.0%), but not unseen ones.
- **FaceNet triplet-loss embeddings** (128-d). Choosing the checkpoint on validation cows gave the **best verification of any model** (EER 16.7%, ROC-AUC 91.6%).
- An optimisation pass (ArcFace, GeM pooling, test-time augmentation, score fusion) reached **85.0%** on seen cows and **68.8% Rank-1** on unseen cows. With only 36 test cows, though, **all models' confidence intervals overlap**.

![Week 3 key results](reports/figures/week3/week3_key_results.png)

### Week 4: Robustness and latency
**Notebooks:** `04a_mpala_week4_jpeg`, `04b_mpala_week4_latency_tsne` · **Details:** Week 4 README, [`reports/week4_summary.md`](reports/week4_summary.md)

- **JPEG compression:**
  - **Quality 50** cuts file size to a third with no significant accuracy loss.
  - **Quality 25** costs up to 17 pp Rank-1.
  - Verification is far more robust than identification.
- **Latency:** about **7 ms per photo on a GPU** vs **204 ms on a CPU** (≈30× faster), and **0.5 s from a phone photo to an identity on a CPU alone**.
- **t-SNE:** cows form clusters, but they overlap (silhouette 0.13–0.18). The best verification model works by pushing different cows further apart.
- **Data check:** found **6 paint ID-mark photos** and 1 non-muzzle crop that the detector had treated as muzzles, plus two ID typos (`0656`, `MM105`). None changes the results.

![t-SNE](reports/figures/week4/week4_tsne.png)

### Deployment (beyond the brief)
**Notebook:** `05_mpala_deployment` · **Module:** `src/mpala_deploy.py`

- **No retraining for new cows:** a cow is registered by storing the fingerprints of a few photos.
- **Foreign-cow handling:** two thresholds, chosen on validation cows and tested on unseen cows, give a three-way answer: *identified*, *uncertain* or *not registered*. With about 18 cows registered:
  - **92%** of confident answers about registered cows are correct;
  - **87%** of foreign cows are caught (rejected or flagged).
- **Registry size matters:** Rank-1 drops from **64%** among 36 cows to **46%** among 242, so searching within one **herd** is far more accurate than searching every cow.
- **Two photos per check** raise Rank-1 from 68% to 75%, with no retraining.

![Foreign-cow experiment](reports/figures/deployment/foreign_cow_experiment.png)

---

## Demo

The deployment notebook launches a **Gradio web app** with a temporary public link that works on any phone or laptop while the notebook runs. The demo registry holds **239 cows**. Three test cows (**L21, L29, L30**) are kept back as **foreign cows**, to show what happens to a cow that is not registered. Cows are grouped into demo herds by ID prefix (**Herd L**, **Herd M**, **Herd N**), because the dataset has no farm records.

### 🔍 Check a cow
Answers the everyday question: **does this cow belong to my herd, and which cow is it?**

1. **Choose where to search:** one herd, or *All registered cows*.
2. **Add a photo** of the muzzle (upload, phone camera or paste), plus optionally 1–2 more photos of the same cow. Extra photos are averaged, which makes the check more reliable.
3. **Press "Check this cow".** The app finds the muzzle with YOLO, crops and enhances it, computes its fingerprint and compares it with **every cow** in the chosen group.

It always shows the detected muzzle (blue box), the 300 × 300 crop sent to the model, the **5 closest registered cows** with their best-matching photos and similarity scores, and a decision:

| Decision | When | What the app does next |
|---|---|---|
| ✅ **Belongs to the herd: cow X** | similarity above the accept threshold (0.89) | "Check complete" |
| ⚠️ **Not sure: possibly cow X** | similarity between the thresholds (0.78–0.89) | Asks *"Is this cow X?"*. **Yes** adds the photo to X's record, so future checks improve; **No** goes to registration; **Not sure** ends the check. |
| ❌ **Doesn't belong to your herd** | similarity below 0.78 | A pop-up warning, then *"Would you like to register this cow?"*. **Yes** opens *Register a new cow* with the photo already attached; **No** ends with *"All checks done"* and nothing is added. If the cow matches someone in **another herd**, the app says so (it may have moved herds). |

It also warns about photos it cannot judge reliably: muzzle too small (move closer), blurry, or low detection confidence.

![Check a cow: cow 027 identified with similarity 0.97](reports/figures/deployment/app_check_a_cow.png)

*A field photo taken through a fence, with a handler's hand in view: identified as cow **027** with similarity 0.97 after searching all 239 cows. The next best match (046) is far behind at 0.81.*

### ➕ Register a new cow
Adds a cow to the registry **in seconds, with no retraining**.

1. Enter a **cow ID**.
2. Choose a **herd**, or type a **new herd name** (e.g. *Herd S*).
3. Upload **3–10 photos** of the muzzle, ideally from different angles.
4. Press **Register**.

The app detects and crops the muzzle in each photo, stores the fingerprints, and shows the stored crops. The cow can be checked immediately. Arriving here from a failed check carries the photo over automatically.

![Register a new cow](reports/figures/deployment/app_register.png)

*Registering a cow with four photos into a new herd, Herd S. The registry grows from 239 to 240 cows instantly.*

### ✅ Verify a claimed ID
Checks **one photo against one claimed cow**, e.g. *"the seller says this is cow M94: is it?"* (a sale, an insurance claim or a vaccination record). The answer is ✅ *same cow*, ⚠️ *not sure*, or ❌ *not this cow*, with the similarity score. Unlike *Check a cow*, it does not search the rest of the registry.

### 📋 Registry
Lists every registered cow, grouped by herd, with its number of photos. **Reset demo registry** restores the original 239 cows, so the foreign-cow demo can be repeated.

### Running the demo
Open `05_mpala_deployment` in Colab with a **T4 GPU** and choose *Run all*; the public link appears in Section 11 after about 15–20 minutes. A suggested run-through:
1. **Check** a registered cow's photo: identified.
2. **Check** a foreign cow (e.g. L21) in **Herd L**: "doesn't belong to your herd" → **Yes, register it**.
3. **Register** it with a few more photos, then **check** the same photo again: found, with no retraining.

---

## Repository structure

```
mpala-muzzle-id/
├── README.md                      ← this page
├── PROGRESS.md                    ← dated log of work, decisions and problems
├── CONTRIBUTING.md                ← how the team works on GitHub and Colab
├── notebooks/
│   ├── week0_export/              ← Roboflow export, cow IDs, animal-disjoint split
│   ├── week1_eda/                 ← EDA (+ Week 1 README)
│   ├── week2_preprocessing_detection/  ← preprocessing, YOLO ROI (+ Week 2 README)
│   ├── week3_…/                   ← class imbalance and embeddings (+ Week 3 README)
│   ├── week4_robustness_and_latency/   ← JPEG, latency, t-SNE (+ Week 4 README)
│   └── deployment/                ← deployment experiment and Gradio app
├── src/                           ← reusable modules (data, preprocessing, Week 4, deployment)
├── data/                          ← small tables only (splits.csv, label_audit.csv)
├── reports/                       ← weekly summaries and figures
└── docs/                          ← design decisions, field protocol
```

Images and model weights are **not** stored in the repository: they live in Roboflow (version 1) and on Google Drive (`MyDrive/MPALA/`). Every notebook runs in Google Colab, in week order; each one saves its outputs to Drive for the next.

---

## Limitations

- **Small dataset for this task.** The embedding model learned from only **170 cows**, and the test set has only **36**, so Rank-1 confidence intervals are about ±5 pp and most model differences are not significant.
- **Identification is not yet reliable enough to run unsupervised.** 64–69% Rank-1 among 36 cows, and 46% among 242, makes the system a **shortlist assistant**: a person should confirm uncertain results.
- **It can't tell "unrecognised" from "new".** A registered cow whose photo is not recognised scores just like a cow that isn't registered, so a low score means "check", not "definitely new".
- **Sensitive to photo quality.** Far-away, blurry, overexposed or partly hidden muzzles cause most failures, both in detection and in recognition.
- **Data issues:**
  - 570 photos were never annotated due to them being blur or other undocumented reasons;
  - some non-muzzle photos (paint ID marks) and two ID typos remain in the source data;
  - camera models and some field details are inferred rather than recorded.

- **Single runs.** Each model was trained and evaluated once (seed 42), with no estimate of run-to-run variation.
- **No duplicate check on registration.** The app will register photos of an already-registered cow under a new ID without warning, so the same animal can end up in the registry twice.
- **Demo only.** The app runs from a Colab session; it is not hosted permanently, and the thresholds depend on registry size.

## Suggestions for improvement

**Data (biggest impact)**
- Photograph **more cows**, several hundred or more, over **several sessions** each, so the model learns what stays the same about a cow across days, light and angles.
- Follow a **close-up protocol** (the muzzle filling most of the frame, in shade), and photograph painted IDs **separately** from the muzzle photos.
- Annotate the 570 missing photos, remove the non-muzzle crops and fix the ID typos in Roboflow.
- Train **VGG16_BN** with the same setup for a direct backbone comparison, and run fixed-length (30–50 epoch) baselines to show the full training curves.

**Models**
- Train on the larger dataset with metric-learning losses (triplet + ArcFace); run **VGG16_BN** and repeated seeds to compare fairly.
- Add **JPEG and blur augmentation** so the model is robust to phone uploads.
- Make the embedding model lighter (e.g. MobileNet or quantisation) so it can run **on the phone**.

**System**
- **Search by herd or farm** by default, and recalibrate the thresholds for each registry size.
- Require **two photos from different angles** per check, and reject bad photos immediately with the quality checks.
- **Check for duplicates before registering:** compare the new photos with the registry and warn *"these photos look like cow 062: already registered?"* before creating a new ID.
- Add a proper **foreign-cow evaluation** to every future model, so that the rate of wrongly accepting unregistered cows is tracked, not just accuracy.
- Host the app permanently (e.g. a private **Hugging Face Space** inside an organisation) with saved registrations, after discussing data sharing with the lecturer and MPALA.

---

