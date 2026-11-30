"""MPALA Week 4 - Student A: robustness to lossy JPEG compression (100% / 50% / 25% quality).

Two deployment scenarios are scored for every model and quality:
  query_only : cows were ENROLLED with clean photos (gallery as stored); field photos (queries) arrive compressed.
               This is the realistic case - registration happens once, identification happens over a slow network.
  all        : gallery AND query photos are compressed (enrolment also done over the low-bandwidth link).
'original' (quality None) = photos as stored, which reproduces the Week 3 test numbers and is the reference row.
Closed-set (170 seen cows) uses compressed held-out photos; for embedding models the fit photos act as the gallery
(clean in query_only, compressed in all).

    df = run_jpeg_experiments(ctx, cfg, CKPT_DIR, WEEK4)          # -> metrics/week4_jpeg_results.csv / .md + figures
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from mpala_w3_eval import classification_metrics, open_set_eval, retrieval_scores, verification_metrics, wilson_ci
from mpala_w3_train import load_checkpoint
from mpala_w4_common import (DEFAULT_MODELS, QUALITIES, JpegCompress, available_models, checkpoint_path, extract_split,
                             has_logits, jpeg_bytes)

MODES = ("query_only", "all")


def _qname(q):
    return "original" if q is None else f"{q}%"


# ----------------------------------------------------------------------------- bandwidth
def compression_sizes(paths, qualities=QUALITIES, size=300, max_images=200, seed=42):
    """Mean encoded size (KB) of the stored crops at each quality, and ratio vs the stored file."""
    rng = np.random.default_rng(seed)
    paths = list(paths)
    paths = [paths[i] for i in rng.choice(len(paths), min(max_images, len(paths)), replace=False)]
    rows = []
    for q in qualities:
        kb = []
        for p in paths:
            if q is None:
                kb.append(Path(p).stat().st_size / 1024)
            else:
                with Image.open(p) as im:
                    kb.append(jpeg_bytes(im.convert("RGB").resize((size, size)), q) / 1024)
        rows.append(dict(quality=_qname(q), mean_kb=float(np.mean(kb))))
    out = pd.DataFrame(rows)
    out["size_vs_original"] = out.mean_kb / out.mean_kb.iloc[0]
    return out


# ----------------------------------------------------------------------------- one model
def evaluate_model_jpeg(exp, ctx, cfg, ckpt_dir, out_dir, qualities=QUALITIES, modes=MODES, label=None):
    """All qualities x modes for one Week 3 checkpoint. Cached in metrics/week4_jpeg_<exp>.json (cfg.resume)."""
    out_dir = Path(out_dir)
    cache = out_dir / "metrics" / f"week4_jpeg_{exp}.json"
    if cfg.resume and cache.exists():
        print(f"[jpeg:{exp}] already finished -> loading {cache.name}")
        return pd.DataFrame(json.loads(cache.read_text()))
    model, kind, mcfg, ck = load_checkpoint(checkpoint_path(ckpt_dir, exp))
    logits = has_logits(model, kind)
    size, t0 = mcfg.size, time.time()
    get = lambda df, lm, q: extract_split(model, df, lm, cfg, size, ctx.pre, q)
    clean = dict(test=get(ctx.test, ctx.test_map, None), hold=get(ctx.hold, ctx.label_map, None))
    if not logits:
        clean["fit"] = get(ctx.fit, ctx.label_map, None)
    is_query = (ctx.test.role == "query").to_numpy()
    rows = []
    for q in qualities:
        comp = clean if q is None else dict(test=get(ctx.test, ctx.test_map, q), hold=get(ctx.hold, ctx.label_map, q),
                                            **({} if logits else {"fit": get(ctx.fit, ctx.label_map, q)}))
        for mode in (("reference",) if q is None else modes):
            # test cows: queries always at quality q; gallery clean (query_only) or compressed (all)
            feats = np.where(is_query[:, None], comp["test"]["feats"],
                             comp["test"]["feats"] if mode == "all" else clean["test"]["feats"])
            o = open_set_eval(feats, ctx.test, ctx.test_map, cfg.open_minority_lt)[0]
            v = verification_metrics(feats, clean["test"]["labels"])
            if logits:
                scores = comp["hold"]["logits"]
            else:
                gal = comp["fit"] if mode == "all" else clean["fit"]
                scores = retrieval_scores(comp["hold"]["feats"], gal["feats"], gal["labels"], ctx.num_classes)
            c = classification_metrics(scores, comp["hold"]["labels"], ctx.minority_cls)[0]
            rows.append(dict(exp=exp, model=label or DEFAULT_MODELS.get(exp, exp), quality=_qname(q),
                             quality_num=100.5 if q is None else q, mode=mode,
                             open_rank1=o["top1"], open_rank1_ci=wilson_ci(o["top1"], o["n_query"]), open_rank5=o["top5"],
                             open_map=o["map"], open_macro_f1=o["macro_f1"], roc_auc=v["roc_auc"], eer=v["eer"],
                             tar_at_far1pct=v["tar_at_far1pct"], closed_top1=c["top1"], closed_top5=c["top5"],
                             closed_macro_f1=c["macro_f1"], n_query=o["n_query"], n_holdout=c["n_samples"]))
        print(f"[jpeg:{exp}] {_qname(q):>8}: " + "  ".join(
            f"{r['mode']} r1 {r['open_rank1']:.3f} EER {r['eer']:.3f} closed {r['closed_top1']:.3f}"
            for r in rows if r["quality"] == _qname(q)))
    df = pd.DataFrame(rows)
    ref = df[df["mode"] == "reference"].iloc[0]
    for m in ("open_rank1", "open_map", "eer", "closed_top1"):
        df[f"delta_{m}_pp"] = 100 * (df[m] - ref[m])                      # change vs original photos (percentage points)
    df["minutes"] = round((time.time() - t0) / 60, 1)
    cache.write_text(df.to_json(orient="records"))
    model = get = None                                   # free GPU memory before the next model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return df


# ----------------------------------------------------------------------------- all models + deliverables
def run_jpeg_experiments(ctx, cfg, ckpt_dir, out_dir, models=None, qualities=QUALITIES, modes=MODES):
    out_dir = Path(out_dir)
    for sub in ("metrics", "figures"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    models = available_models(ckpt_dir, models)
    df = pd.concat([evaluate_model_jpeg(e, ctx, cfg, ckpt_dir, out_dir, qualities, modes, lab) for e, lab in models.items()],
                   ignore_index=True)
    df.to_csv(out_dir / "metrics" / "week4_jpeg_results.csv", index=False)
    sizes = compression_sizes(ctx.test.path, qualities, cfg.size)
    sizes.to_csv(out_dir / "metrics" / "week4_jpeg_sizes.csv", index=False)
    (out_dir / "metrics" / "week4_jpeg_results.md").write_text(jpeg_markdown(df, sizes))
    plot_jpeg_curves(df, out_dir / "figures" / "week4_jpeg_degradation.png")
    return df


def jpeg_markdown(df, sizes=None):
    pct = lambda v: f"{100 * v:.1f}%"
    ci = lambda t: f"{100 * t[0]:.0f}-{100 * t[1]:.0f}"
    dpp = lambda v: "-" if abs(v) < 1e-9 else f"{v:+.1f}"
    lines = ["# Week 4 - JPEG compression robustness", "",
             "Test cows: 36 unseen animals (open-set + verification); closed-set: held-out photos of the 170 training cows.",
             "`query_only` = clean enrolment gallery, compressed field queries (realistic); `all` = everything compressed.",
             "Δ = change vs original photos in percentage points. 95% CI = Wilson interval over query photos.", ""]
    if sizes is not None:
        lines += ["## Bandwidth (mean size of a 300x300 crop)", "", "| Quality | Mean size | vs original |", "|---|---|---|"]
        lines += [f"| {r.quality} | {r.mean_kb:.1f} KB | {100 * r.size_vs_original:.0f}% |" for r in sizes.itertuples()]
        lines.append("")
    for model, g in df.groupby("model", sort=False):
        lines += [f"## {model}", "",
                  "| Quality | Scenario | Open Rank-1 | 95% CI | Δ Rank-1 | mAP | EER | Δ EER | ROC-AUC | Closed Top-1 | Δ Closed |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            lines.append(f"| {r.quality} | {r.mode} | {pct(r.open_rank1)} | {ci(r.open_rank1_ci)} | {dpp(r.delta_open_rank1_pp)} | "
                         f"{pct(r.open_map)} | {pct(r.eer)} | {dpp(r.delta_eer_pp)} | {pct(r.roc_auc)} | {pct(r.closed_top1)} | "
                         f"{dpp(r.delta_closed_top1_pp)} |")
        lines.append("")
    return "\n".join(lines)


def plot_jpeg_curves(df, path):
    import matplotlib.pyplot as plt
    metrics = [("open_rank1", "Open-set Rank-1 (unseen cows)"), ("eer", "EER (lower is better)"),
               ("closed_top1", "Closed-set Top-1 (seen cows)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, (model, g) in enumerate(df.groupby("model", sort=False)):
        ref = g[g["mode"] == "reference"]
        for mode, ls in (("query_only", "-"), ("all", "--")):
            s = pd.concat([ref, g[g["mode"] == mode]]).sort_values("quality_num", ascending=False)
            for ax, (m, _) in zip(axes, metrics):
                ax.plot(range(len(s)), s[m], ls, marker="o", color=colors[i % len(colors)],
                        label=f"{model} [{mode}]" if m == "open_rank1" else None)
        ticks = pd.concat([ref, g[g["mode"] == "query_only"]]).sort_values("quality_num", ascending=False).quality.tolist()
    for ax, (m, t) in zip(axes, metrics):
        ax.set_xticks(range(len(ticks))); ax.set_xticklabels(ticks)
        ax.set(xlabel="JPEG quality", title=t); ax.grid(alpha=.3)
    fig.legend(loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("Week 4: accuracy under lossy JPEG compression (solid = clean gallery, dashed = all compressed)")
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


def save_jpeg_examples(paths, path, qualities=QUALITIES, size=300, n=3, zoom=0.30, seed=7):
    """Rows = photos; columns = each quality, full crop + 3x zoom of the centre (where beads/ridges are)."""
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    paths = list(paths)
    pick = [paths[i] for i in rng.choice(len(paths), min(n, len(paths)), replace=False)]
    fig, axes = plt.subplots(len(pick) * 2, len(qualities), figsize=(2.6 * len(qualities), 5.2 * len(pick)))
    axes = np.atleast_2d(axes)
    for r, p in enumerate(pick):
        with Image.open(p) as im:
            base = im.convert("RGB").resize((size, size))
        for c, q in enumerate(qualities):
            img = base if q is None else JpegCompress(q)(base)
            h = int(size * zoom); t = (size - h) // 2
            crop = img.crop((t, t, t + h, t + h)).resize((size, size), Image.NEAREST)
            for k, tile in enumerate((img, crop)):
                ax = axes[2 * r + k, c]; ax.imshow(tile); ax.axis("off")
                if r == 0 and k == 0:
                    ax.set_title(_qname(q), fontsize=10)
    fig.suptitle("JPEG quality vs muzzle detail (odd rows: crop; even rows: 3x centre zoom)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
