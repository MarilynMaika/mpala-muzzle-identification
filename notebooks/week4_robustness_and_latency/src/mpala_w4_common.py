"""MPALA Week 4 - shared helpers (used by both students; edit only by agreement).

* JpegCompress / build_eval_transform : evaluation transform with optional Pillow JPEG re-compression.
* DEFAULT_MODELS / checkpoint_path    : the Week 3 checkpoints evaluated in Week 4 (read from MPALA_week3/checkpoints).
* embeddings_from_checkpoint          : features of any split (optionally JPEG-compressed) saved as .npz for t-SNE.
Week 3 modules (mpala_w3_*.py) are imported, never modified.
"""
import io
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2 as T

from mpala_w3_data import IMAGENET_MEAN, IMAGENET_STD
from mpala_w3_eval import extract
from mpala_w3_train import _loader, ckpt_name, load_checkpoint

# Models compared in Week 4. Keys = Week 3 experiment names; values = labels used in tables and plots.
DEFAULT_MODELS = {
    "wce_aug": "WCE + heavy aug (classifier, row 3)",
    "facenet_triplet": "FaceNet triplet 128-d (row 4)",
    "facenet_triplet_sel": "FaceNet triplet, val-cow selection (v2 row 5)",
}
QUALITIES = (None, 100, 50, 25)          # None = photo as stored (no re-compression), the reference row


class JpegCompress:
    """PIL -> PIL: re-encode with Pillow's JPEG encoder at `quality` (1-95 typical, 100 = best) and decode again.
    Pillow's default 4:2:0 chroma subsampling is kept, as on phones / messaging apps."""

    def __init__(self, quality):
        self.quality = int(quality)

    def __call__(self, img):
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=self.quality)
        buf.seek(0)
        from PIL import Image
        out = Image.open(buf)
        out.load()
        return out

    def __repr__(self):
        return f"JpegCompress(quality={self.quality})"


def jpeg_bytes(img, quality):
    """Size in bytes of `img` encoded at `quality` (None = PNG-free estimate: re-encode at 100 is NOT the original)."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    return buf.tell()


def build_eval_transform(size=300, pre=None, quality=None):
    """Week 3 'eval' transform, with JPEG compression applied FIRST (camera -> compression -> upload -> server)."""
    steps = [JpegCompress(quality)] if quality is not None else []
    if pre is not None:
        steps.append(pre)
    steps += [T.Resize((size, size), antialias=True), T.ToImage(), T.ToDtype(torch.float32, scale=True),
              T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(steps)


def checkpoint_path(ckpt_dir, exp, backbone="resnet50"):
    p = Path(ckpt_dir) / ckpt_name(exp, backbone)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - is MPALA_week3/checkpoints mounted and was '{exp}' trained?")
    return p


def available_models(ckpt_dir, models=None):
    """Keep only the models whose checkpoint exists (prints what is skipped)."""
    out = {}
    for exp, label in (models or DEFAULT_MODELS).items():
        try:
            checkpoint_path(ckpt_dir, exp)
            out[exp] = label
        except FileNotFoundError as e:
            print("skip:", e)
    return out


def has_logits(model, kind):
    return kind == "classifier" or getattr(model, "margin_head", None) is not None


def extract_split(model, df, label_map, cfg, size, pre=None, quality=None, device=None):
    """Features / logits / labels of every photo in `df`, optionally JPEG-compressed."""
    device = device or next(model.parameters()).device
    tf = build_eval_transform(size, pre, quality)
    return extract(model, _loader(df, label_map, tf, cfg), device, cfg.amp)


def embeddings_from_checkpoint(ckpt, ctx, cfg, out_path, split="test", quality=None):
    """Write an .npz with the same keys as Week 3's test_embeddings_128d.npz for any checkpoint / split / quality.
    Classifier checkpoints give their 2048-d penultimate features."""
    model, kind, mcfg, _ = load_checkpoint(ckpt)
    df, lm = {"test": (ctx.test, ctx.test_map), "val": (ctx.val, ctx.val_map)}[split]
    e = extract_split(model, df, lm, cfg, mcfg.size, ctx.pre, quality)
    np.savez_compressed(out_path, embeddings=e["feats"], animal_id=df.animal_id.to_numpy().astype(str), label=e["labels"],
                        role=df.role.to_numpy().astype(str), path=df.path.to_numpy().astype(str))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path
