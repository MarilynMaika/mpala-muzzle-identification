# Design decisions

Each decision: what we chose, why, and what we gave up. Add new ones at the bottom.

| # | Decision | Why | Trade-off |
|---|---|---|---|
| 1 | **Split by animal**, not by image | The same cow in train and test lets the model "recognise" it from near-identical photos; test scores would be inflated. The test set must contain **unseen cows**. | Fewer cows to train on |
| 2 | **70 / 15 / 15 by animal** (170 / 36 / 36 cows), seed 42 | Brief asks for 70 / 30; the 30% is halved into validation (tuning) and test (final score). | Smaller test set than a plain 70 / 30 |
| 3 | Split **stratified by photo count** | Each split gets both well- and sparsely-photographed cows; image shares end up within 0.6 points of the cow shares. | none |
| 4 | Exclude cows with **< 4 usable photos** | Too few to train on and to evaluate with gallery/query images (preprocessing guide). | 2 cows (5 images) lost |
| 5 | Ignore Roboflow's own split | Roboflow splits by image, which leaks cows across splits. | none |
| 6 | Cow ID from **tag first, filename second** | Date-stamped photos carry the ID only in the Roboflow tag (e.g. `M94`); `cattle_` photos carry it in the filename. All 4,994 images matched. | Depends on the Roboflow API (tags are not in the export zip) |
| 7 | Keep the **570 unannotated images** out of training for now | No box = no crop; using them as "no muzzle" examples would teach the detector to miss muzzles. | ~11% of photos unused; the detector in Step 2 can recover them |
| 8 | **Lite data package** on Drive | The full zip (5.66 GB) did not fit; full-resolution crops keep quality measurements valid. | Full photos only as 1280 px previews |
| 9 | **Resize to 300 × 300 before enhancement** | CLAHE tiles and the sharpening radius act at the same scale for every muzzle (crops range from ~300 to 3,000+ px). | none measurable |
| 10 | **Letterbox**, not stretch | Stretching distorts bead shape and spacing, the identifying features. | Black bars waste some pixels |
| 11 | **CLAHE clip 2.0, 8 × 8 tiles** | 2.42× contrast with unsharp 1.0 while keeping clipped pixels at 3.8%; the most widely used CLAHE setting. | Noise rises 3.96× |
| 12 | **Unsharp mask** (σ 1.5, amount 1.0) over the paper's 3 × 3 kernel | Kernel: +35% contrast but almost 2× the noise, and visibly speckled. The brief asks for an unsharp mask. | Slightly less contrast; kernel kept as an ablation option |
| 13 | YOLO detector trained on **train cows only**; detector boxes used for **all** crops | Honest end-to-end evaluation; train and test crops are made the same way. | Slightly less precise than hand boxes |
| 14 | Separate notebooks per stage, outputs saved to Drive | Colab disconnects and GPU quotas; each stage can be re-run alone. | More files to manage |
