"""MPALA muzzle preprocessing: crop -> resize to 300x300 -> CLAHE -> unsharp mask.

Why this order: resizing first means CLAHE tiles and the sharpening radius act at the SAME scale for every
image, whether the muzzle was 300 px or 3,000 px wide in the original photo. Sharpening at full resolution and
then shrinking would throw most of the sharpening away.

Use it three ways:
    from mpala_preprocess import PreprocessConfig, preprocess
    out = preprocess(rgb_array, box=(x, y, w, h))                    # numpy uint8 RGB, 300x300

    from mpala_preprocess import MuzzlePreprocess                    # in a torchvision pipeline (PIL in, PIL out)
    tf = transforms.Compose([MuzzlePreprocess(), transforms.ToTensor()])

    python mpala_preprocess.py --src crops_dir --dst processed_dir   # whole folder, keeps sub-folders
"""
import argparse
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class PreprocessConfig:
    size: int = 300                 # final square size (brief: 300 x 300)
    resize_mode: str = "letterbox"  # 'letterbox' keeps the muzzle's shape (pads with black); 'stretch' distorts it
    box_pad: float = 0.10           # extra margin around a detection box, per side
    clahe_clip: float = 2.0         # CLAHE clipping limit: higher = stronger local contrast (and more noise)
    clahe_grid: int = 8             # CLAHE tiles per side
    sharpen: str = "unsharp"        # 'unsharp' (Gaussian unsharp mask), 'kernel' (paper's 3x3 filter) or 'none'
    unsharp_sigma: float = 1.5      # blur radius of the unsharp mask, in pixels of the 300 px image
    unsharp_amount: float = 1.0     # strength: output = image + amount * (image - blurred)
    unsharp_threshold: int = 0      # only sharpen where |image - blurred| > threshold (protects flat areas)

    def to_dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------- building blocks
def crop_box(img, box, pad=0.0):
    """Crop (x, y, w, h) in pixels, expanded by `pad` of the box size on each side, clipped to the image."""
    h_img, w_img = img.shape[:2]
    x, y, w, h = box
    px, py = w * pad, h * pad
    x0, y0 = int(max(0, x - px)), int(max(0, y - py))
    x1, y1 = int(min(w_img, x + w + px)), int(min(h_img, y + h + py))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError(f"box {box} is empty after clipping to a {w_img}x{h_img} image")
    return img[y0:y1, x0:x1]


def resize_square(img, size=300, mode="letterbox"):
    """Resize to size x size. 'letterbox' keeps the aspect ratio and pads; 'stretch' ignores it."""
    h, w = img.shape[:2]
    if mode == "stretch":
        interp = cv2.INTER_AREA if size < max(h, w) else cv2.INTER_CUBIC
        return cv2.resize(img, (size, size), interpolation=interp)
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    top, left = (size - nh) // 2, (size - nw) // 2
    return cv2.copyMakeBorder(r, top, size - nh - top, left, size - nw - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def clahe_rgb(img, clip=2.0, grid=8):
    """CLAHE on the lightness channel only (LAB), so colours are not shifted."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def unsharp_mask(img, sigma=1.5, amount=1.0, threshold=0):
    """Classic unsharp mask: sharpened = image + amount * (image - GaussianBlur(image))."""
    f = img.astype(np.float32)
    blurred = cv2.GaussianBlur(f, (0, 0), sigma)
    detail = f - blurred
    if threshold > 0:
        detail = np.where(np.abs(detail) > threshold, detail, 0)
    return np.clip(f + amount * detail, 0, 255).astype(np.uint8)


def kernel_sharpen(img):
    """The 3x3 sharpening filter used by Islam et al. (2024): [[0,-1,0],[-1,5,-1],[0,-1,0]]."""
    k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
    return cv2.filter2D(img, -1, k)


def content_slice(crop_shape, size=300, mode="letterbox", margin=3):
    """(slice_y, slice_x) of the real image area inside a letterboxed square, shrunk by `margin` px so
    measurements are not affected by the sharp edge between image and black padding."""
    if mode != "letterbox":
        return slice(margin, size - margin), slice(margin, size - margin)
    h, w = crop_shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    top, left = (size - nh) // 2, (size - nw) // 2
    return slice(top + margin, top + nh - margin), slice(left + margin, left + nw - margin)


def letterbox_mask(img, size, mode):
    """Boolean mask of the padded border (so enhancement does not touch it)."""
    if mode != "letterbox":
        return None
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    top, left = (size - nh) // 2, (size - nw) // 2
    m = np.ones((size, size), bool); m[top:top + nh, left:left + nw] = False
    return m


# ----------------------------------------------------------------------------- full pipeline
def preprocess(img, box=None, cfg=None, return_steps=False):
    """img: uint8 RGB array. box: optional (x, y, w, h) muzzle box. Returns 300x300 uint8 RGB.
    return_steps=True also returns a dict of the intermediate images (for figures)."""
    cfg = cfg or PreprocessConfig()
    crop = crop_box(img, box, cfg.box_pad) if box is not None else img
    resized = resize_square(crop, cfg.size, cfg.resize_mode)
    pad = letterbox_mask(crop, cfg.size, cfg.resize_mode)

    enhanced = clahe_rgb(resized, cfg.clahe_clip, cfg.clahe_grid) if cfg.clahe_clip > 0 else resized.copy()
    if cfg.sharpen == "unsharp":
        sharp = unsharp_mask(enhanced, cfg.unsharp_sigma, cfg.unsharp_amount, cfg.unsharp_threshold)
    elif cfg.sharpen == "kernel":
        sharp = kernel_sharpen(enhanced)
    else:
        sharp = enhanced
    if pad is not None:                              # keep the padding pure black
        enhanced[pad] = 0; sharp[pad] = 0
    if return_steps:
        return sharp, {"crop": crop, "resized": resized, "clahe": enhanced, "final": sharp}
    return sharp


def load_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_rgb(path, img, quality=95):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in {".jpg", ".jpeg"} else []
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), params)


# ----------------------------------------------------------------------------- measurements
def sharpness(img):
    """Variance of the Laplacian on the grey image (higher = more edge detail)."""
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())


def local_contrast(img, k=15):
    """Mean local standard deviation of grey level (how much texture stands out)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mu = cv2.blur(g, (k, k)); mu2 = cv2.blur(g * g, (k, k))
    return float(np.sqrt(np.clip(mu2 - mu * mu, 0, None)).mean())


# ----------------------------------------------------------------------------- PyTorch / torchvision wrapper
class MuzzlePreprocess:
    """torchvision-style transform: PIL image (already cropped to the muzzle) -> preprocessed PIL 300x300."""

    def __init__(self, cfg=None):
        self.cfg = cfg or PreprocessConfig()

    def __call__(self, pil_img):
        from PIL import Image
        return Image.fromarray(preprocess(np.asarray(pil_img.convert("RGB")), None, self.cfg))

    def __repr__(self):
        return f"MuzzlePreprocess({self.cfg})"


# ----------------------------------------------------------------------------- folder CLI
def process_folder(src, dst, cfg=None, overwrite=False):
    src, dst = Path(src), Path(dst)
    n = 0
    for p in sorted(src.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            out = dst / p.relative_to(src).with_suffix(".jpg")
            if out.exists() and not overwrite:
                continue
            save_rgb(out, preprocess(load_rgb(p), None, cfg))
            n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--clip", type=float, default=2.0); ap.add_argument("--amount", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=1.5); ap.add_argument("--size", type=int, default=300)
    a = ap.parse_args()
    cfg = PreprocessConfig(size=a.size, clahe_clip=a.clip, unsharp_amount=a.amount, unsharp_sigma=a.sigma)
    print(process_folder(a.src, a.dst, cfg), "images written to", a.dst)
