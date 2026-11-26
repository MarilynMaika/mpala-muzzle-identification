"""MPALA data utilities: animal-disjoint splitter and a PyTorch Dataset over cattle folders.

Folder layout (one folder per cow, folder name = animal_id):
    cow_images/
        M94/20261107_181144.jpg
        003/cattle_003_3.jpg
        ...

Command line:
    python mpala_data.py build-folders --audit label_audit.csv --out cow_images
    python mpala_data.py split  --root cow_images --out splits.csv [--ratios 0.70 0.15 0.15] [--seed 42] [--min-images 4]
    python mpala_data.py verify --root cow_images --splits splits.csv

In Python:
    from mpala_data import split_animals, verify_split, MuzzleDataset
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------- folders
def scan_cow_folders(root):
    """One row per image: animal_id (= folder name), path, rel_path."""
    root = Path(root)
    rows = [dict(animal_id=d.name, path=str(p), rel_path=f"{d.name}/{p.name}")
            for d in sorted(root.iterdir()) if d.is_dir()
            for p in sorted(d.iterdir()) if p.is_file() and p.suffix.lower() in IMG_EXTS]
    return pd.DataFrame(rows, columns=["animal_id", "path", "rel_path"])


def build_cow_folders(audit_csv, out_dir):
    """Copy every usable image (has a cow ID and a muzzle box) from the Roboflow export into out_dir/<animal_id>/.
    File names match annotations.csv (rel_path = '<animal_id>/<original name>.jpg')."""
    audit = pd.read_csv(audit_csv, dtype={"animal_id": str})
    good = audit[audit.animal_id.notna() & (audit.n_muzzle > 0)]
    out = Path(out_dir)
    for r in good.itertuples():
        dst = out / r.animal_id / (Path(r.orig_name).stem + Path(r.export_path).suffix.lower())
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(r.export_path, dst)
    return scan_cow_folders(out)


# ----------------------------------------------------------------------------- splitter
# --- split_animals start
def split_animals(counts, ratios=(0.70, 0.15, 0.15), seed=42, min_images=4):
    """Assign whole animals to train / val / test.

    counts     : {animal_id: number of usable images}
    ratios     : (train, val, test) fractions of ANIMALS; use (0.7, 0, 0.3) for a plain 70/30 split
    min_images : animals with fewer images are excluded
    Stratified by image count: animals are ordered by count, and val/test animals are taken at evenly
    spaced positions, so every split gets both well- and sparsely-photographed cows. Deterministic for a seed.
    """
    counts = pd.Series(counts).astype(int)
    counts.index = counts.index.astype(str)
    eligible = counts[counts >= min_images].sort_index()
    rng = np.random.default_rng(seed)
    tiebreak = pd.Series(rng.random(len(eligible)), index=eligible.index)
    order = sorted(eligible.index, key=lambda a: (eligible[a], tiebreak[a]))
    n = len(order)
    n_te = max(1, int(round(n * ratios[2])))
    n_va = max(1, int(round(n * ratios[1]))) if ratios[1] > 0 else 0
    off_te, off_va = rng.random(), rng.random()
    te_pos = {int((i + off_te) * n / n_te) for i in range(n_te)}
    rest = [i for i in range(n) if i not in te_pos]
    va_pos = {rest[int((i + off_va) * len(rest) / n_va)] for i in range(n_va)} if n_va else set()
    split = ["test" if i in te_pos else "val" if i in va_pos else "train" for i in range(n)]
    df = pd.DataFrame({"animal_id": order, "split": split})
    df["n_images"] = df.animal_id.map(eligible)
    return df.sort_values("animal_id").reset_index(drop=True)
# --- split_animals end


def verify_split(splits, images=None):
    """Raise AssertionError on any leakage; return a summary table.
    splits : DataFrame with animal_id, split (one row per animal)
    images : optional DataFrame with animal_id (and path) for an image-level check"""
    splits = splits.copy(); splits["animal_id"] = splits.animal_id.astype(str)
    assert splits.animal_id.is_unique, "an animal_id appears in more than one row of splits.csv"
    assert set(splits.split) <= set(SPLITS), f"unknown split names: {set(splits.split) - set(SPLITS)}"
    sets = {s: set(splits.animal_id[splits.split == s]) for s in SPLITS}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        both = sets[a] & sets[b]
        assert not both, f"animals in both {a} and {b}: {sorted(both)[:10]}"
    summary = splits.groupby("split").agg(animals=("animal_id", "size"))
    if images is not None:
        img = images.copy(); img["animal_id"] = img.animal_id.astype(str)
        img["split"] = img.animal_id.map(dict(zip(splits.animal_id, splits.split)))
        per_animal = img.dropna(subset=["split"]).groupby("animal_id").split.nunique()
        assert (per_animal <= 1).all(), "images of one animal fall in different splits"
        summary["images"] = img.groupby("split").size()
        summary["images_%"] = (summary.images / summary.images.sum() * 100).round(1)
    summary["animals_%"] = (summary.animals / summary.animals.sum() * 100).round(1)
    return summary.reindex([s for s in SPLITS if s in summary.index])


# ----------------------------------------------------------------------------- PyTorch Dataset
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:          # lets the splitter run without PyTorch installed
    torch, Dataset = None, object


class MuzzleDataset(Dataset):
    """Iterates over the cattle folders of ONE split and returns (image, label).

    root       : folder of cow folders
    splits     : splits.csv path or DataFrame (animal_id, split)
    split      : 'train', 'val' or 'test'
    transform  : torchvision transform applied to the PIL image (default: none, returns PIL)
    boxes_csv  : optional annotations.csv (rel_path,x,y,w,h); if given, the muzzle box is cropped first
    box_pad    : fraction added around the box on each side
    label_map  : {animal_id: int}; default numbers this split's animals 0..K-1. For a classifier, build
                 it from the train split and reuse it; val/test animals are unseen, so they are evaluated
                 by embedding matching (gallery/query), not by this label.
    """

    def __init__(self, root, splits, split, transform=None, boxes_csv=None, box_pad=0.10, label_map=None):
        self.root, self.split, self.transform, self.box_pad = Path(root), split, transform, box_pad
        splits = pd.read_csv(splits, dtype={"animal_id": str}) if not isinstance(splits, pd.DataFrame) else splits
        ids = set(splits.animal_id.astype(str)[splits.split == split])
        files = scan_cow_folders(self.root)
        self.samples = files[files.animal_id.isin(ids)].reset_index(drop=True)
        self.animal_ids = sorted(self.samples.animal_id.unique())
        self.label_map = label_map or {a: i for i, a in enumerate(self.animal_ids)}
        self.samples["label"] = self.samples.animal_id.map(self.label_map)
        missing = self.samples.label.isna().sum()
        assert missing == 0, f"{missing} images belong to animals not in label_map"
        self.boxes = {}
        if boxes_csv is not None:
            b = pd.read_csv(boxes_csv)
            self.boxes = {r.rel_path: (r.x, r.y, r.w, r.h) for r in b.itertuples()}

    def __len__(self):
        return len(self.samples)

    def class_counts(self):
        return self.samples.animal_id.value_counts().sort_index()

    def load_pil(self, i):
        from PIL import Image, ImageOps
        r = self.samples.iloc[i]
        with Image.open(r.path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
        if r.rel_path in self.boxes:
            x, y, w, h = self.boxes[r.rel_path]
            px, py = w * self.box_pad, h * self.box_pad
            img = img.crop((max(0, x - px), max(0, y - py), min(img.width, x + w + px), min(img.height, y + h + py)))
        return img

    def __getitem__(self, i):
        img = self.load_pil(i)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.samples.label.iat[i])


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-folders"); b.add_argument("--audit", required=True); b.add_argument("--out", required=True)
    s = sub.add_parser("split"); s.add_argument("--root", required=True); s.add_argument("--out", default="splits.csv")
    s.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    s.add_argument("--seed", type=int, default=42); s.add_argument("--min-images", type=int, default=4)
    v = sub.add_parser("verify"); v.add_argument("--root", required=True); v.add_argument("--splits", required=True)
    a = ap.parse_args()

    if a.cmd == "build-folders":
        files = build_cow_folders(a.audit, a.out)
        print(f"{len(files)} images in {files.animal_id.nunique()} cow folders under {a.out}")
    elif a.cmd == "split":
        files = scan_cow_folders(a.root)
        counts = files.groupby("animal_id").size()
        splits = split_animals(counts, tuple(a.ratios), a.seed, a.min_images)
        splits.to_csv(a.out, index=False)
        print(f"{len(counts)} animals, {len(splits)} with >= {a.min_images} images; wrote {a.out}")
        print(verify_split(splits, files))
    elif a.cmd == "verify":
        splits = pd.read_csv(a.splits, dtype={"animal_id": str})
        print(verify_split(splits, scan_cow_folders(a.root)))
        print("PASS: zero animal_id overlap across splits")


if __name__ == "__main__":
    main()
