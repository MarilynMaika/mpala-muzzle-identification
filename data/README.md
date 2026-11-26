# Data

**No images are stored in this repository.** They are large (about 5.7 GB) and are kept in Roboflow and on Google Drive. Only small tables that define the experiments go here, so anyone can reproduce our exact split.

## Files to keep in this folder (add them from Google Drive)
Copy these from `mpala_week1_lite.zip` (Drive) or from the EDA outputs zip, and commit them:

| File | Size | What it is |
|---|---|---|
| `splits.csv` | ~5 KB | **The official split:** one row per cow, `animal_id, split, n_images`. Every notebook must use this file. |
| `label_audit.csv` | ~1 MB | One row per exported image: cow ID, size, muzzle box, issue flag |
| `missing_boxes.csv` | ~40 KB | The 570 images without a muzzle box (annotation to-do list) |
| `eda_summary.json` | ~5 KB | Key Week 1 numbers |

## Where everything else lives

| What | Where | Made by |
|---|---|---|
| Raw photos + boxes | Roboflow workspace `mpala-cow-muzzle-dataset`, project `muzzle-annotation-0fzpo`, **version 1** | annotation |
| `mpala_week1_lite.zip` (muzzle crops + previews + CSVs, 4.5 GB) | Google Drive `MyDrive/` | `00_roboflow_export_and_split`, Section 11 |
| `week2_step1_outputs.zip` (module, settings, figures) | Google Drive `MyDrive/` | `02a_step1_preprocessing` |
| `MPALA_week2/` (YOLO weights, `roi_300.zip`, manifest) | Google Drive `MyDrive/` | `02b_step2_yolo_roi` |

To share Drive files with your teammate, right-click the file in Google Drive → **Share** → add their email.

## Dataset facts
- 4,994 images, 244 cows; 4,424 usable images (cow ID + muzzle box); 570 not yet annotated.
- Final split: 170 train / 36 validation / 36 test cows; 3,116 / 668 / 635 images; zero cow overlap.
