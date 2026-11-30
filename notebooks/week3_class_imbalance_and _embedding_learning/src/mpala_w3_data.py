"""MPALA Week 3 - data utilities: split hygiene, fit/holdout + gallery/query protocols,
class weights, augmentation pipelines, Dataset and the P x K sampler used for triplet training.

Protocol (why there are several partitions)
-------------------------------------------
The project split is animal-disjoint: val and test cows are NEVER seen in training. Therefore:
  * train cows  -> `fit` images (trained on) + `holdout` images (last ~20% of each cow's photos, never trained on).
                  A classifier is judged on `holdout` = CLOSED-SET accuracy on seen cows (this is where Weighted CE
                  matters, and what "minority class = <5 train images" refers to).
  * val / test cows (unseen) -> each cow's photos are split into `gallery` (first half) / `query` (second half).
                  Models are judged by matching query embeddings to the gallery = OPEN-SET identification.
Contiguous blocks (natural filename order) are used instead of random picks so burst-photo twins (7.2% of images,
Week 1) stay on the same side and do not inflate the scores.
"""
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from PIL import Image
from torch.utils.data import Dataset, Sampler

SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # same as mpala_preprocess / Week 2


# ----------------------------------------------------------------------------- reproducibility
def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s); random.seed(s)


# ----------------------------------------------------------------------------- crops folder (unzipping is done in the notebook)
def find_roi_root(base):
    base = Path(base)
    cands = [base, base / "roi_300"] + [p for p in sorted(base.glob("*")) if p.is_dir()]
    for c in cands:
        if all((c / s).is_dir() for s in SPLITS):
            return c
    raise FileNotFoundError(f"no folder with train/ val/ test/ found under {base}")


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def scan_roi(root):
    """One row per crop: animal_id (folder name), split, path, name. Files are in natural filename order."""
    root, rows = Path(root), []
    for split in SPLITS:
        for d in sorted((root / split).iterdir()):
            if not d.is_dir():
                continue
            files = sorted((p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS), key=lambda p: natural_key(p.name))
            rows += [(d.name, split, str(p), p.name) for p in files]
    return pd.DataFrame(rows, columns=["animal_id", "split", "path", "name"])


# ----------------------------------------------------------------------------- split hygiene
def assert_split_hygiene(df, manifest_csv=None):
    """Raise AssertionError on any animal_id overlap between splits; cross-check with roi_manifest.csv."""
    sets = {s: set(df.animal_id[df.split == s]) for s in SPLITS}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        both = sets[a] & sets[b]
        assert not both, f"LEAKAGE: animals in both {a} and {b}: {sorted(both)[:10]}"
    if manifest_csv is not None:
        m = pd.read_csv(manifest_csv, dtype={"animal_id": str})
        assert (m.groupby("animal_id").split.nunique() <= 1).all(), "manifest: an animal appears in >1 split"
        ms = m.drop_duplicates("animal_id").set_index("animal_id").split
        folder = df.drop_duplicates("animal_id").set_index("animal_id").split
        common = folder.index.intersection(ms.index)
        bad = common[folder[common].values != ms[common].values]
        assert len(bad) == 0, f"folders disagree with roi_manifest.csv for animals: {list(bad)[:10]}"
        print(f"manifest check OK: {len(common)} animals agree; {len(folder.index.difference(ms.index))} folder animals "
              f"not in manifest; {len(ms.index.difference(folder.index))} manifest animals without crops")
    summary = df.groupby("split").agg(animals=("animal_id", "nunique"), images=("path", "size")).reindex(list(SPLITS))
    print("PASS: zero animal_id overlap across train / val / test")
    return summary


def make_fit_holdout(train_df, holdout_frac=0.20):
    """Per training cow: last block of photos (>=1) -> holdout, the rest -> fit. Returns (fit_df, hold_df)."""
    fit, hold = [], []
    for _, g in train_df.groupby("animal_id", sort=True):
        g = g.sort_values("name", key=lambda s: s.map(natural_key))
        n_h = max(1, int(round(len(g) * holdout_frac)))
        n_h = min(n_h, len(g) - 1)
        fit.append(g.iloc[:len(g) - n_h]); hold.append(g.iloc[len(g) - n_h:])
    return pd.concat(fit).reset_index(drop=True), pd.concat(hold).reset_index(drop=True)


def make_gallery_query(split_df):
    """Per cow: first half of the photos = gallery, second half = query (contiguous, so burst twins stay together)."""
    out = []
    for _, g in split_df.groupby("animal_id", sort=True):
        g = g.sort_values("name", key=lambda s: s.map(natural_key)).copy()
        n_g = max(1, len(g) // 2)
        g["role"] = ["gallery"] * n_g + ["query"] * (len(g) - n_g)
        out.append(g)
    return pd.concat(out).reset_index(drop=True)


# ----------------------------------------------------------------------------- class weights
def compute_class_weights(counts, power=1.0):
    """Inverse-frequency weights w_c = N / (C * n_c) (power=1) or smoothed n_c^-power, rescaled to mean 1.0.
    counts: array of images per class, in label order."""
    n = np.asarray(counts, dtype=np.float64)
    w = (n.sum() / (len(n) * n)) if power == 1.0 else n ** (-power)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


# ----------------------------------------------------------------------------- transforms
class SaltPepperNoise(nn.Module):
    """Random salt-and-pepper noise on a float image in [0,1]: `amount` of the pixels become black or white."""

    def __init__(self, amount=0.02, p=0.5):
        super().__init__(); self.amount, self.p = amount, p

    def forward(self, x):
        if torch.rand(1).item() > self.p:
            return x
        x = x.as_subclass(torch.Tensor).clone()
        r = torch.rand(x.shape[-2:])
        x[:, r < self.amount / 2] = 0.0
        x[:, r > 1 - self.amount / 2] = 1.0
        return x


MEAN_PIXEL = tuple(int(round(255 * m)) for m in IMAGENET_MEAN)   # fill colour that normalises to ~0 (not black)


def build_transforms(kind, size=300, pre=None, flip_p=0.5):
    """kind='eval' / 'basic': resize + ImageNet normalisation only (baseline and all evaluation).
    kind='heavy'   : Week 3 farm-condition augmentation (kept unchanged so the Week 3 rows stay reproducible).
    kind='heavy_v2': ridge-preserving farm augmentation (v2, see below). TRAIN split only.
    `pre` = optional PIL->PIL transform (e.g. MuzzlePreprocess for CLAHE+unsharp) applied first.
    Erasing/noise act on raw [0,1] pixels, before Normalize."""
    first = [pre] if pre is not None else []
    tail = [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    norm = [T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if kind == "heavy_v2":
        # v2 changes vs 'heavy' (all motivated by fine bead/ridge identity cues):
        #  * scale/translation jitter (RandomResizedCrop + small affine): the real nuisance between two photos of the same
        #    muzzle is YOLO framing/distance, which 'heavy' never simulated;
        #  * rotation +-10 deg with mean-colour fill instead of +-15 deg black corners (black wedges look like mud masks);
        #  * horizontal flip controlled by flip_p - set 0.0: a mirrored muzzle is a *different* bead pattern;
        #  * weaker blur (sigma <= 0.8, p=0.15), sparser salt-pepper, ONE blackout (<= 8% area) instead of two;
        #  * JPEG re-compression (q 50-95) - field photos are WhatsApp/phone JPEGs and Week 4 tests JPEG robustness.
        aug = [T.RandomResizedCrop((size, size), scale=(0.70, 1.0), ratio=(0.85, 1.18), antialias=True),
               T.RandomAffine(degrees=10, translate=(0.04, 0.04), fill=MEAN_PIXEL)]
        if flip_p > 0:
            aug.append(T.RandomHorizontalFlip(p=flip_p))
        aug += [T.RandomApply([T.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.2, hue=0.02)], p=0.8),
                T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 0.8))], p=0.15)]
        to_u8 = [T.ToImage()]
        if hasattr(T, "JPEG"):                                                    # torchvision >= 0.20, needs uint8
            to_u8.append(T.RandomApply([T.JPEG((50, 95))], p=0.3))
        pix = [SaltPepperNoise(amount=0.01, p=0.2),
               T.RandomErasing(p=0.4, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0)]
        return T.Compose(first + aug + to_u8 + [T.ToDtype(torch.float32, scale=True)] + pix + norm)
    first.append(T.Resize((size, size), antialias=True))
    if kind in ("eval", "basic"):
        return T.Compose(first + tail + norm)
    if kind == "heavy":
        aug = [
            T.RandomRotation(degrees=15, fill=0),                                   # -15 .. +15 degrees
            T.RandomHorizontalFlip(p=flip_p),
            T.RandomApply([T.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.2, hue=0.02)], p=0.8),
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.2))], p=0.3),
        ]
        pix = [SaltPepperNoise(amount=0.02, p=0.4),
               T.RandomErasing(p=0.5, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0),   # blackout = mud / occlusion
               T.RandomErasing(p=0.25, scale=(0.02, 0.06), ratio=(0.3, 3.3), value=0)]
        return T.Compose(first + aug + tail + pix + norm)
    raise ValueError(kind)


def denormalize(x):
    m = torch.tensor(IMAGENET_MEAN).view(3, 1, 1); s = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x.cpu() * s + m).clamp(0, 1)


# ----------------------------------------------------------------------------- dataset + sampler
class MuzzleROIDataset(Dataset):
    """Rows of a DataFrame (path, animal_id) -> (image tensor, label, row index)."""

    def __init__(self, df, label_map, transform):
        self.df = df.reset_index(drop=True)
        self.paths = self.df.path.tolist()
        self.labels = self.df.animal_id.map(label_map).to_numpy()
        assert not pd.isna(self.labels).any(), "some animals are missing from label_map"
        self.labels = self.labels.astype(np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), int(self.labels[i]), i


class PKBatchSampler(Sampler):
    """Batches of P animals x K images (needed for online triplet mining). Cows with < K images are sampled with
    replacement. Re-seeded every epoch; call set_epoch(e)."""

    def __init__(self, labels, p=16, k=4, batches_per_epoch=None, seed=42):
        self.labels, self.p, self.k, self.seed, self.epoch = np.asarray(labels), p, k, seed, 0
        self.by_class = {c: np.flatnonzero(self.labels == c) for c in np.unique(self.labels)}
        self.classes = np.array(sorted(self.by_class))
        assert len(self.classes) >= p, f"need at least P={p} animals"
        self.n_batches = batches_per_epoch or math.ceil(len(self.labels) / (p * k))

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        for _ in range(self.n_batches):
            batch = []
            for c in rng.choice(self.classes, self.p, replace=False):
                idx = self.by_class[c]
                batch += rng.choice(idx, self.k, replace=len(idx) < self.k).tolist()
            yield batch
