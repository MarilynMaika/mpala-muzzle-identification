# Week 2 Step 1 summary: Preprocessing module

Notebook: [`02a_step1_preprocessing`](../notebooks/week2_preprocessing_detection/02a_step1_preprocessing.ipynb) · Module: [`src/mpala_preprocess.py`](../src/mpala_preprocess.py) · Figures: [`figures/week2_step1/`](figures/week2_step1/)

## Pipeline
**crop muzzle (+10% margin) → resize to 300 × 300 (letterbox) → CLAHE on the lightness channel (clip 2.0, 8 × 8 tiles) → unsharp mask (σ = 1.5 px, amount = 1.0)**

The module can be used three ways: on a single image (`preprocess(img, box)`), as a torchvision transform (`MuzzlePreprocess`), or on a whole folder from the command line (`python src/mpala_preprocess.py --src … --dst …`). It was tested on 8 crops → tensor `(8, 3, 300, 300)`, normalised with ImageNet statistics.

![Pipeline steps](figures/week2_step1/01_pipeline_steps.png)

## Effect on the muzzle pattern
- Sharpness rises at every step, e.g. cow 053: **460 → 1,473 → 5,476**.
- Bead and ridge patterns (cows 053, 003) become much clearer.
- **Limits:** out-of-focus photos (L4, sharpness 26) stay blurry; glare spots grow (M23); hair gets sharpened too (044), which is a reason to crop tightly with YOLO.

![Zoom](figures/week2_step1/02_zoom_before_after.png)

## Choosing the settings
5 CLAHE clip limits × 4 sharpening strengths, measured on 150 training crops:

| Setting | Contrast gain | Noise gain | Pixels clipped |
|---|---|---|---|
| Unprocessed | 1.00× | 1.00× | 1.4% |
| CLAHE 2.0 only | 1.81× | 2.18× | 0.7% |
| **CLAHE 2.0 + unsharp 1.0 (chosen)** | **2.42×** | **3.96×** | **3.8%** |
| CLAHE 2.0 + unsharp 1.5 | 2.74× | 4.87× | 6.3% |
| CLAHE 4.0 + unsharp 1.5 | 3.48× | 6.55× | 10.5% |

Contrast always comes with noise. The chosen setting more than doubles contrast while keeping clipped pixels (where detail is lost) under 4%.

![Settings grid](figures/week2_step1/03_settings_grid.png)

## Unsharp mask vs the paper's 3 × 3 kernel
| Method | Sharpness | Noise | Local contrast |
|---|---|---|---|
| CLAHE only | 1,800 | 6.7 | 27.6 |
| **CLAHE + unsharp mask (ours)** | 6,622 | **12.2** | 36.8 |
| CLAHE + 3 × 3 kernel (paper) | 31,798 | 23.4 | 49.5 |

The kernel gives +35% contrast but almost twice the noise and looks speckled. The unsharp mask is the default, and the kernel stays available as an ablation for Week 3.

![Unsharp vs kernel](figures/week2_step1/05_unsharp_vs_kernel.png)

## Letterbox vs stretch
Stretching a wide crop (2004 × 1146) into a square distorts bead spacing; letterboxing keeps the true shape.

![Letterbox](figures/week2_step1/06_letterbox_vs_stretch.png)
