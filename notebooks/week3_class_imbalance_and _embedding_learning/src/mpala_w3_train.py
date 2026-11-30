"""MPALA Week 3 - experiment runners (v2).

    ctx = prepare_context(roi_root, manifest_csv, out_dir, cfg)
    run_classifier_experiment('baseline', ctx, cfg, use_wce=False, aug='basic')      # Standard CE
    run_classifier_experiment('wce',      ctx, cfg, use_wce=True,  aug='basic')      # Experiment 1
    run_classifier_experiment('wce_aug',  ctx, cfg, use_wce=True,  aug='heavy')      # Experiment 2
    run_triplet_experiment(ctx, cfg)                                                  # Experiment 3 (FaceNet, 128-d)
    build_ablation(ctx.dirs['metrics'], ctx.dirs['figures'])                          # Deliverable

v2 additions (the default Cfg keeps every Week 3 setting; improvements are opt-in via v2_cfg()):
    cfg2 = v2_cfg()
    run_classifier_experiment('wce_aug_v2', ctx, cfg2, use_wce=True, aug='heavy_v2')
    run_embedding_experiment('facenet_triplet_sel', ctx, replace(cfg, select_metric='val_combo', patience=10))
    run_embedding_experiment('facenet_arcface_v2', ctx, cfg2)
    evaluate_checkpoint('facenet_arcface_v2', ctx, cfg2, tta=DEFAULT_TTA)            # '+TTA' row, no retraining
    run_fusion_experiment(ctx, cfg2, 'wce_aug_v2', 'facenet_arcface_v2')             # hybrid scoring row
Finished experiments are skipped on re-run (cfg.resume) so a Colab disconnect only costs the running experiment.

Model selection (v2): with cfg.select_metric != 'val_loss' every runner picks its checkpoint on the UNSEEN validation
cows (open-set rank-1 / mAP / EER). The held-out photos of the training cows are then used only for the closed-set
report, and the test cows only once at the end - no split is used for both selection and reporting.
"""
import json
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from mpala_w3_data import (MuzzleROIDataset, PKBatchSampler, assert_split_hygiene, build_transforms, compute_class_weights,
                           make_fit_holdout, make_gallery_query, scan_roi, seed_everything, seed_worker)
from mpala_w3_eval import (DEFAULT_TTA, classification_metrics, extract, fuse_features, open_set_eval, plot_ablation,
                           plot_class_weights, plot_confusion, plot_curves, retrieval_scores, verification_metrics, wilson_ci)
from mpala_w3_models import ClassifierNet, FaceNetResNet50, multi_similarity_loss, triplet_loss


# ----------------------------------------------------------------------------- configuration
@dataclass
class Cfg:
    seed: int = 42
    backbone: str = "resnet50"            # 'resnet50' | 'vgg16_bn' | 'wide_resnet50_2'
    pretrained: bool = True
    size: int = 300
    # classifier training
    epochs: int = 30                      # brief: 30-50
    batch_size: int = 32
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 1e-2            # AdamW
    dropout: float = 0.3
    warmup_epochs: int = 1
    patience: int = 8                     # early stopping on the selection metric
    wce_power: float = 1.0                # 1.0 = w_c = N/(C n_c); 0.5 = smoothed (square-root) inverse frequency
    label_smoothing: float = 0.0          # v2: 0.1
    mix_p: float = 0.0                    # v2 option: probability of CutMix/MixUp per batch (0 = off)
    # backbone / head options (v2; defaults = Week 3 architecture, so old checkpoints load unchanged)
    pool: str = "avg"                     # 'avg' | 'gem'
    last_stride: int = 2                  # 2 | 1  (1 = 19x19 final map at 300 px; resnet-family only)
    neck: str = "none"                    # classifier: 'none' | 'bnneck'
    # triplet / embedding training
    emb_dim: int = 128
    margin: float = 0.3
    mining: str = "hard"                  # 'hard' | 'semihard'
    semihard_warmup_epochs: int = 3       # gentler mining first, then `mining`
    P: int = 16
    K: int = 4
    triplet_epochs: int = 40
    triplet_aug: str = "heavy"            # 'heavy' | 'heavy_v2' | 'basic'
    emb_bn: bool = False                  # v2: BatchNorm on the 128-d embedding before L2-normalisation
    pair_loss: str = "triplet"            # 'triplet' | 'multisim' | 'none'
    id_loss: str = "none"                 # 'none' | 'arcface' | 'cosface' | 'proxyanchor'
    pair_weight: float = 1.0
    id_weight: float = 1.0
    arc_s: float = 30.0                   # scale  (proxyanchor: alpha, use 32)
    arc_m: float = 0.30                   # margin (proxyanchor: delta, use 0.1; cosface: 0.35)
    margin_warmup_epochs: int = 0         # ramp the angular margin 0 -> arc_m over these epochs
    proxy_lr_mult: float = 10.0           # lr of the class-weight / proxy matrix = lr_head * this
    ms_alpha: float = 2.0                 # Multi-Similarity loss hyper-parameters (paper defaults)
    ms_beta: float = 50.0
    ms_lam: float = 0.5
    ms_eps: float = 0.1
    # model selection
    select_metric: str = "val_loss"       # 'val_loss' (Week 3) | 'val_rank1' | 'val_r1_eer' | 'val_combo' (v2)
    tta: tuple = ()                       # test-time augmentation views for the FINAL evaluation, e.g. DEFAULT_TTA
    # data protocol
    holdout_frac: float = 0.20
    minority_lt: int = 5                  # "minority class" = fewer than 5 FIT images (closed-set)
    open_minority_lt: int = 10            # open-set: unseen cows with fewer than 10 photos in total
    apply_clahe: bool = False             # set True only if roi_300 crops were NOT already CLAHE/unsharp-processed
    flip_p: float = 0.5
    # system
    amp: bool = True
    num_workers: int = 2
    resume: bool = True


def v2_cfg(**overrides):
    """Recommended v2 settings (see the audit). Everything not listed keeps its Week 3 value."""
    kw = dict(select_metric="val_combo", patience=10, epochs=40, triplet_epochs=60,
              label_smoothing=0.1, wce_power=0.5, dropout=0.4,
              pool="gem", last_stride=1, neck="bnneck", emb_bn=True,
              flip_p=0.0, triplet_aug="heavy_v2",
              pair_loss="triplet", id_loss="arcface", arc_s=30.0, arc_m=0.30, margin_warmup_epochs=3)
    kw.update(overrides)
    return Cfg(**kw)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _cfg_from_dict(d):
    names = {f.name for f in fields(Cfg)}
    kw = {k: (tuple(v) if k == "tta" and v is not None else v) for k, v in (d or {}).items() if k in names}
    return Cfg(**kw)


# ----------------------------------------------------------------------------- context
def prepare_context(roi_root, manifest_csv, out_dir, cfg):
    """Scan crops, assert zero animal overlap, build fit/holdout (train cows) and gallery/query (val/test cows)."""
    out = Path(out_dir)
    dirs = {k: out / k for k in ("checkpoints", "figures", "metrics")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    df = scan_roi(roi_root)
    summary = assert_split_hygiene(df, manifest_csv)
    fit, hold = make_fit_holdout(df[df.split == "train"], cfg.holdout_frac)
    val, test = make_gallery_query(df[df.split == "val"]), make_gallery_query(df[df.split == "test"])
    label_map = {a: i for i, a in enumerate(sorted(df[df.split == "train"].animal_id.unique()))}
    counts = fit.groupby("animal_id").size().reindex(list(label_map)).to_numpy()
    pre = None
    if cfg.apply_clahe:
        from mpala_preprocess import MuzzlePreprocess
        pre = MuzzlePreprocess()
    ctx = SimpleNamespace(df=df, fit=fit, hold=hold, val=val, test=test, label_map=label_map, num_classes=len(label_map),
                          fit_counts=counts, minority_cls=counts < cfg.minority_lt,
                          class_weights=compute_class_weights(counts, cfg.wce_power), dirs=dirs, pre=pre, summary=summary,
                          val_map={a: i for i, a in enumerate(sorted(val.animal_id.unique()))},
                          test_map={a: i for i, a in enumerate(sorted(test.animal_id.unique()))})
    ctx.pre_note = "CLAHE+unsharp applied here" if pre else "crops used as stored (no extra enhancement)"
    return ctx


def _loader(df, label_map, tf, cfg, shuffle=False, drop_last=False, batch_sampler=None):
    ds = MuzzleROIDataset(df, label_map, tf)
    g = torch.Generator(); g.manual_seed(cfg.seed)
    # persistent_workers=False: persistent iterators were inherited by the workers of the next loader and garbage-
    # collected there, which produced the harmless but noisy "AssertionError: can only test a child process" spam.
    kw = dict(num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker, generator=g,
              persistent_workers=False)
    if batch_sampler is not None:
        return DataLoader(ds, batch_sampler=batch_sampler, **kw)
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle, drop_last=drop_last, **kw)


def _scheduler(opt, epochs, warmup):
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup))
    if warmup <= 0:
        return cos
    return torch.optim.lr_scheduler.SequentialLR(
        opt, [torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=warmup), cos], milestones=[warmup])


def ckpt_name(exp, backbone):
    if exp == "facenet_triplet" and backbone == "resnet50":
        return "best_facenet_triplet.pth"                                     # Week 3 name, kept for Week 4 hand-off
    return f"best_{exp}_model.pth" if backbone == "resnet50" else f"best_{exp}_model_{backbone}.pth"


def _emb_backbone(cfg):
    return cfg.backbone if cfg.backbone in ("resnet50", "wide_resnet50_2") else "resnet50"


# ----------------------------------------------------------------------------- model construction / loading
def build_model(kind, cfg, num_classes, backbone=None):
    if kind == "classifier":
        return ClassifierNet(backbone or cfg.backbone, num_classes, cfg.pretrained, cfg.dropout, cfg.pool,
                             cfg.last_stride if (backbone or cfg.backbone) != "vgg16_bn" else 2, cfg.neck)
    return FaceNetResNet50(cfg.emb_dim, cfg.pretrained, backbone or _emb_backbone(cfg), cfg.pool, cfg.last_stride,
                           cfg.emb_bn, cfg.id_loss, num_classes, cfg.arc_s, cfg.arc_m, cfg.label_smoothing)


def load_checkpoint(path, device=None):
    """Rebuild any Week 3 / v2 checkpoint. Returns (model, kind, cfg, ckpt dict)."""
    device = device or _device()
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = replace(_cfg_from_dict(ck.get("cfg")), pretrained=False)
    kind = ck.get("kind") or ("embedding" if "emb_dim" in ck else "classifier")
    n = ck.get("num_classes", 0)
    model = build_model(kind, cfg, n, ck.get("backbone"))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), kind, cfg, ck


# ----------------------------------------------------------------------------- selection on unseen validation cows
def _val_scores(model, val_dl, ctx, cfg, device, amp):
    ve = extract(model, val_dl, device, amp)
    o = open_set_eval(ve["feats"], ctx.val, ctx.val_map, cfg.open_minority_lt)[0]
    eer = verification_metrics(ve["feats"], ve["labels"])["eer"]
    return ve, dict(val_rank1=o["top1"], val_map=o["map"], val_eer=eer)


def _select_score(metric, row):
    """Higher is better. 'val_combo' averages rank-1, mAP and 1-EER: on a 36-cow split rank-1 alone moves in ~3 pp
    steps from a handful of queries, mAP/EER use every image and make the choice of epoch far less noisy."""
    if metric == "val_loss":
        return -row["val_loss"]
    if metric == "val_rank1":
        return row["val_rank1"]
    if metric == "val_r1_eer":
        return row["val_rank1"] - row["val_eer"]
    if metric == "val_combo":
        return (row["val_rank1"] + row["val_map"] + (1.0 - row["val_eer"])) / 3.0
    raise ValueError(metric)


# ----------------------------------------------------------------------------- shared evaluation
def full_evaluation(model, ctx, cfg, has_logits, tta=None):
    """Closed-set (held-out photos of seen cows) + open-set and verification (unseen val and test cows)."""
    device = _device()
    tta = tuple(tta) if tta else (tuple(cfg.tta) if cfg.tta else None)
    tf = build_transforms("eval", cfg.size, ctx.pre)
    out, extras = {}, {}
    hold = extract(model, _loader(ctx.hold, ctx.label_map, tf, cfg), device, cfg.amp, tta)
    if has_logits:
        scores = hold["logits"]
    else:
        fit = extract(model, _loader(ctx.fit, ctx.label_map, tf, cfg), device, cfg.amp, tta)
        scores = retrieval_scores(hold["feats"], fit["feats"], fit["labels"], ctx.num_classes)
    out["closed"], pred = classification_metrics(scores, hold["labels"], ctx.minority_cls)
    out["closed_scoring"] = "logits" if has_logits else "retrieval vs fit photos"
    out["tta"] = list(tta) if tta else []
    extras["closed"] = (hold["labels"], pred)
    for name, d, lm in (("val", ctx.val, ctx.val_map), ("test", ctx.test, ctx.test_map)):
        e = extract(model, _loader(d, lm, tf, cfg), device, cfg.amp, tta)
        out[f"open_{name}"], y_q, p_q = open_set_eval(e["feats"], d, lm, cfg.open_minority_lt)
        out[f"verif_{name}"] = verification_metrics(e["feats"], e["labels"])
        extras[name] = dict(feats=e["feats"], labels=e["labels"], y_q=y_q, pred_q=p_q)
    return out, extras


def _finish(tag, exp, backbone, model, ctx, cfg, hist, best, t0, has_logits, title):
    d = ctx.dirs
    res, extras = full_evaluation(model, ctx, cfg, has_logits)
    res.update(exp=exp, backbone=backbone, best_val_loss=float(best["val_loss"]), best_epoch=int(best["epoch"]),
               select_metric=cfg.select_metric, best_select=float(best.get("score", float("nan"))),
               epochs_run=int(len(hist)), train_minutes=round((time.time() - t0) / 60, 1),
               params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 1), cfg=asdict(cfg), crops=ctx.pre_note)
    hist.to_csv(d["metrics"] / f"{tag}_history.csv", index=False)
    plot_curves(hist, d["figures"] / f"{tag}_curves.png", title)
    y, p = extras["closed"]
    plot_confusion(y, p, d["figures"] / f"{tag}_confusion_closedset.png", f"{title}: closed-set (seen cows)")
    names = [a for a, _ in sorted(ctx.test_map.items(), key=lambda kv: kv[1])]
    plot_confusion(extras["test"]["y_q"], extras["test"]["pred_q"], d["figures"] / f"{tag}_confusion_openset_test.png",
                   f"{title}: open-set (unseen test cows)", class_names=names)
    (d["metrics"] / f"{tag}_results.json").write_text(json.dumps(res, indent=2, default=_json))
    return res, extras


def _is_better(score, best):
    return score > best["score"] + 1e-6


# ----------------------------------------------------------------------------- classifiers (baseline / WCE / WCE+aug)
def run_classifier_experiment(exp, ctx, cfg, use_wce, aug="basic", backbone=None):
    backbone = backbone or cfg.backbone
    tag, d = f"{exp}_{backbone}", ctx.dirs
    rp = d["metrics"] / f"{tag}_results.json"
    if cfg.resume and rp.exists():
        print(f"[{tag}] already finished -> loading {rp.name}")
        return json.loads(rp.read_text())
    seed_everything(cfg.seed)
    device, use_amp = _device(), cfg.amp and torch.cuda.is_available()
    model = build_model("classifier", cfg, ctx.num_classes, backbone).to(device)
    weights = compute_class_weights(ctx.fit_counts, cfg.wce_power).to(device) if use_wce else None   # per-cfg power
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.label_smoothing)
    val_crit = nn.CrossEntropyLoss()                     # unweighted, so "val loss" is comparable across experiments
    kind = aug if aug in ("heavy", "heavy_v2") else "basic"
    train_dl = _loader(ctx.fit, ctx.label_map, build_transforms(kind, cfg.size, ctx.pre, cfg.flip_p), cfg,
                       shuffle=True, drop_last=True)
    eval_tf = build_transforms("eval", cfg.size, ctx.pre)
    hold_dl = _loader(ctx.hold, ctx.label_map, eval_tf, cfg)
    val_dl = _loader(ctx.val, ctx.val_map, eval_tf, cfg)
    mixer = None
    if cfg.mix_p > 0:
        import torchvision.transforms.v2 as T2
        mixer = T2.RandomChoice([T2.CutMix(num_classes=ctx.num_classes, alpha=1.0),
                                 T2.MixUp(num_classes=ctx.num_classes, alpha=0.2)])
    opt = torch.optim.AdamW(model.param_groups(cfg.lr_backbone, cfg.lr_head), weight_decay=cfg.weight_decay)
    sched = _scheduler(opt, cfg.epochs, cfg.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ckpt = d["checkpoints"] / ckpt_name(exp, backbone)
    rows, best, bad, t0 = [], {"val_loss": 1e9, "epoch": 0, "score": -1e9}, 0, time.time()
    print(f"[{tag}] WCE={use_wce}(power {cfg.wce_power}) aug={kind} LS={cfg.label_smoothing} pool={cfg.pool} "
          f"stride={cfg.last_stride} neck={cfg.neck} select={cfg.select_metric} fit={len(ctx.fit)} device={device}")
    for ep in range(1, cfg.epochs + 1):
        model.train(); tl = tc = n = 0
        for x, y, _ in tqdm(train_dl, desc=f"{tag} ep{ep}/{cfg.epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            target = y
            if mixer is not None and torch.rand(1).item() < cfg.mix_p:
                x, target = mixer(x, y)                  # soft (probability) targets; CE supports them directly
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
            loss = crit(logits.float(), target)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); tc += (logits.argmax(1) == y).sum().item(); n += len(y)
        sched.step()
        ho = extract(model, hold_dl, device, use_amp)    # logged for the curves (and used for selection only in legacy mode)
        vl = val_crit(torch.from_numpy(ho["logits"]), torch.from_numpy(ho["labels"])).item()
        va = float((ho["logits"].argmax(1) == ho["labels"]).mean())
        row = dict(epoch=ep, train_loss=tl / n, train_acc=tc / n, val_loss=vl, val_acc=va)
        if cfg.select_metric != "val_loss":
            row.update(_val_scores(model, val_dl, ctx, cfg, device, use_amp)[1])
        row["select"] = _select_score(cfg.select_metric, row)
        rows.append(row)
        extra = (f"  val-cows r1 {row['val_rank1']:.3f} mAP {row['val_map']:.3f} EER {row['val_eer']:.3f}"
                 if "val_rank1" in row else "")
        print(f"  ep{ep:02d} train {tl / n:.3f}/{tc / n:.3f}  held-out {vl:.3f}/{va:.3f}{extra}")
        if _is_better(row["select"], best):
            best, bad = {"val_loss": vl, "epoch": ep, "score": row["select"]}, 0
            torch.save({"model": model.state_dict(), "kind": "classifier", "backbone": backbone,
                        "num_classes": ctx.num_classes, "label_map": ctx.label_map, "epoch": ep, "val_loss": vl,
                        "select_metric": cfg.select_metric, "select_score": row["select"], "cfg": asdict(cfg)}, ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"  early stop at epoch {ep} (best epoch {best['epoch']})"); break
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
    res, _ = _finish(tag, exp, backbone, model, ctx, cfg, pd.DataFrame(rows), best, t0, True, f"{exp} ({backbone})")
    del model; torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- FaceNet / metric learning
def run_triplet_experiment(ctx, cfg):
    """Week 3 entry point, unchanged behaviour with the default Cfg."""
    return run_embedding_experiment("facenet_triplet", ctx, cfg)


def run_embedding_experiment(exp, ctx, cfg):
    """128-d L2-normalised embedding trained with pair loss (triplet | multisim) and/or an angular-margin / proxy loss
    (arcface | cosface | proxyanchor) on P x K batches."""
    backbone = _emb_backbone(cfg)
    tag, d = f"{exp}_{backbone}", ctx.dirs
    rp = d["metrics"] / f"{tag}_results.json"
    if cfg.resume and rp.exists():
        print(f"[{tag}] already finished -> loading {rp.name}")
        return json.loads(rp.read_text())
    assert cfg.pair_loss != "none" or cfg.id_loss != "none", "need at least one loss"
    seed_everything(cfg.seed)
    device, use_amp = _device(), cfg.amp and torch.cuda.is_available()
    model = build_model("embedding", cfg, ctx.num_classes).to(device)
    sampler = PKBatchSampler(ctx.fit.animal_id.map(ctx.label_map).to_numpy(), cfg.P, cfg.K, seed=cfg.seed)
    kind = cfg.triplet_aug if cfg.triplet_aug in ("heavy", "heavy_v2") else "basic"
    train_dl = _loader(ctx.fit, ctx.label_map, build_transforms(kind, cfg.size, ctx.pre, cfg.flip_p), cfg,
                       batch_sampler=sampler)
    val_dl = _loader(ctx.val, ctx.val_map, build_transforms("eval", cfg.size, ctx.pre), cfg)
    opt = torch.optim.AdamW(model.param_groups(cfg.lr_backbone, cfg.lr_head, cfg.lr_head * cfg.proxy_lr_mult),
                            weight_decay=cfg.weight_decay)
    sched = _scheduler(opt, cfg.triplet_epochs, cfg.warmup_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ckpt = d["checkpoints"] / ckpt_name(exp, backbone)
    rows, best, bad, t0 = [], {"val_loss": 1e9, "epoch": 0, "score": -1e9}, 0, time.time()
    print(f"[{tag}] P={cfg.P} K={cfg.K} pair={cfg.pair_loss} id={cfg.id_loss} margin={cfg.margin} arc_m={cfg.arc_m} "
          f"pool={cfg.pool} stride={cfg.last_stride} aug={kind} flip={cfg.flip_p} select={cfg.select_metric} "
          f"batches/epoch={len(sampler)} device={device}")
    for ep in range(1, cfg.triplet_epochs + 1):
        model.train(); sampler.set_epoch(ep)
        mining = "semihard" if ep <= cfg.semihard_warmup_epochs else cfg.mining
        m_ep = cfg.arc_m * min(1.0, ep / cfg.margin_warmup_epochs) if cfg.margin_warmup_epochs > 0 else cfg.arc_m
        tl = fa = n = 0
        for x, y, _ in tqdm(train_dl, desc=f"{tag} ep{ep}/{cfg.triplet_epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                emb = model(x)                                        # float32, unit norm
            loss, frac = emb.sum() * 0.0, 0.0
            if cfg.pair_loss == "triplet":
                lp, frac = triplet_loss(emb, y, cfg.margin, mining)
                loss = loss + cfg.pair_weight * lp
            elif cfg.pair_loss == "multisim":
                lp, frac = multi_similarity_loss(emb, y, cfg.ms_alpha, cfg.ms_beta, cfg.ms_lam, cfg.ms_eps)
                loss = loss + cfg.pair_weight * lp
            if model.margin_head is not None:                         # outside autocast: fp32 cosines / margins
                loss = loss + cfg.id_weight * model.margin_head(emb, y, m=m_ep)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tl += loss.item(); fa += frac; n += 1
        sched.step()
        ve, vs = _val_scores(model, val_dl, ctx, cfg, device, use_amp)      # unseen val cows
        vloss, _ = triplet_loss(torch.from_numpy(ve["feats"]), torch.from_numpy(ve["labels"]), cfg.margin, "hard")
        row = dict(epoch=ep, train_loss=tl / n, val_loss=float(vloss), **vs, active_triplets=fa / n, mining=mining,
                   arc_m=m_ep)
        row["select"] = _select_score(cfg.select_metric, row)
        rows.append(row)
        print(f"  ep{ep:02d} [{mining}] train {tl / n:.3f} (active {fa / n:.0%})  val triplet {float(vloss):.3f}  "
              f"val r1 {vs['val_rank1']:.3f} mAP {vs['val_map']:.3f} EER {vs['val_eer']:.3f}")
        if _is_better(row["select"], best):
            best, bad = {"val_loss": float(vloss), "epoch": ep, "score": row["select"]}, 0
            torch.save({"model": model.state_dict(), "kind": "embedding", "backbone": backbone, "emb_dim": cfg.emb_dim,
                        "num_classes": ctx.num_classes, "label_map": ctx.label_map, "epoch": ep,
                        "val_loss": float(vloss), "select_metric": cfg.select_metric, "select_score": row["select"],
                        "cfg": asdict(cfg)}, ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"  early stop at epoch {ep} (best epoch {best['epoch']})"); break
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
    title = f"{exp} ({backbone}, {cfg.pair_loss}+{cfg.id_loss}, {cfg.emb_dim}-d)"
    res, extras = _finish(tag, exp, backbone, model, ctx, cfg, pd.DataFrame(rows), best, t0,
                          model.margin_head is not None, title)
    t = extras["test"]
    npz = d["metrics"] / ("test_embeddings_128d.npz" if exp == "facenet_triplet" else f"test_embeddings_{exp}.npz")
    np.savez_compressed(npz, embeddings=t["feats"], animal_id=ctx.test.animal_id.to_numpy().astype(str), label=t["labels"],
                        role=ctx.test.role.to_numpy().astype(str), path=ctx.test.path.to_numpy().astype(str))
    print("saved", npz, t["feats"].shape)
    del model; torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- re-evaluation (TTA) and fusion
def _ckpt_path(ctx, exp, backbone="resnet50"):
    p = ctx.dirs["checkpoints"] / ckpt_name(exp, backbone)
    assert p.exists(), f"missing checkpoint {p}"
    return p


def evaluate_checkpoint(exp, ctx, cfg, tta=DEFAULT_TTA, backbone="resnet50", out_exp=None):
    """Re-evaluate a finished experiment's checkpoint (e.g. with TTA) without retraining.
    Writes <out_exp>_<backbone>_results.json (default out_exp = exp + '_tta'), picked up by build_ablation."""
    out_exp = out_exp or (exp + ("_tta" if tta else "_reeval"))
    tag = f"{out_exp}_{backbone}"
    rp = ctx.dirs["metrics"] / f"{tag}_results.json"
    if cfg.resume and rp.exists():
        print(f"[{tag}] already finished -> loading {rp.name}")
        return json.loads(rp.read_text())
    model, kind, mcfg, ck = load_checkpoint(_ckpt_path(ctx, exp, backbone))
    ecfg = replace(cfg, size=mcfg.size, tta=tuple(tta) if tta else ())
    has_logits = kind == "classifier" or getattr(model, "margin_head", None) is not None
    res, _ = full_evaluation(model, ctx, ecfg, has_logits)
    res.update(exp=out_exp, source_exp=exp, backbone=backbone, best_val_loss=float(ck.get("val_loss", float("nan"))),
               best_epoch=int(ck.get("epoch", 0)), select_metric=ck.get("select_metric", "val_loss"),
               cfg=ck.get("cfg"), crops=ctx.pre_note)
    rp.write_text(json.dumps(res, indent=2, default=_json))
    del model; torch.cuda.empty_cache()
    return res


def run_fusion_experiment(ctx, cfg, exp_a="wce_aug", exp_b="facenet_triplet", tta=None, backbone="resnet50",
                          alphas=np.linspace(0, 1, 11)):
    """Hybrid scoring: s = a*cos(classifier penultimate) + (1-a)*cos(128-d embedding). `a` is tuned on the UNSEEN
    validation cows with the cfg.select_metric score (val_combo if legacy), then applied once to the test cows."""
    out_exp = f"fusion_{exp_a}+{exp_b}" + ("_tta" if tta else "")
    tag = f"{out_exp}_{backbone}"
    rp = ctx.dirs["metrics"] / f"{tag}_results.json"
    if cfg.resume and rp.exists():
        print(f"[{tag}] already finished -> loading {rp.name}")
        return json.loads(rp.read_text())
    device = _device()
    tf = build_transforms("eval", cfg.size, ctx.pre)
    parts = {}
    for exp in (exp_a, exp_b):
        model, _, _, _ = load_checkpoint(_ckpt_path(ctx, exp, backbone if exp != "facenet_triplet" else "resnet50"))
        parts[exp] = {nm: extract(model, _loader(df, lm, tf, cfg), device, cfg.amp, tta)["feats"]
                      for nm, df, lm in (("fit", ctx.fit, ctx.label_map), ("hold", ctx.hold, ctx.label_map),
                                         ("val", ctx.val, ctx.val_map), ("test", ctx.test, ctx.test_map))}
        del model; torch.cuda.empty_cache()
    metric = cfg.select_metric if cfg.select_metric != "val_loss" else "val_combo"
    yv = ctx.val.animal_id.map(ctx.val_map).to_numpy()
    sweep = []
    for a in alphas:
        f = fuse_features(parts[exp_a]["val"], parts[exp_b]["val"], a)
        o = open_set_eval(f, ctx.val, ctx.val_map, cfg.open_minority_lt)[0]
        row = dict(alpha=float(a), val_rank1=o["top1"], val_map=o["map"], val_eer=verification_metrics(f, yv)["eer"])
        row["select"] = _select_score(metric, row)
        sweep.append(row)
    sweep = pd.DataFrame(sweep)
    a = float(sweep.loc[sweep.select.idxmax(), "alpha"])
    print(sweep.round(3).to_string(index=False)); print(f"chosen alpha (weight of {exp_a}) = {a:.1f} on val cows")
    F = {k: fuse_features(parts[exp_a][k], parts[exp_b][k], a) for k in ("fit", "hold", "val", "test")}
    yf = ctx.fit.animal_id.map(ctx.label_map).to_numpy(); yh = ctx.hold.animal_id.map(ctx.label_map).to_numpy()
    res = {"closed": classification_metrics(retrieval_scores(F["hold"], F["fit"], yf, ctx.num_classes), yh,
                                            ctx.minority_cls)[0],
           "closed_scoring": "retrieval vs fit photos", "tta": list(tta) if tta else []}
    for nm, df, lm in (("val", ctx.val, ctx.val_map), ("test", ctx.test, ctx.test_map)):
        res[f"open_{nm}"] = open_set_eval(F[nm], df, lm, cfg.open_minority_lt)[0]
        res[f"verif_{nm}"] = verification_metrics(F[nm], df.animal_id.map(lm).to_numpy())
    res.update(exp=out_exp, backbone=backbone, alpha=a, alpha_sweep_val=sweep.to_dict("records"), select_metric=metric,
               best_val_loss=float("nan"), best_epoch=0, crops=ctx.pre_note)
    sweep.to_csv(ctx.dirs["metrics"] / f"{tag}_alpha_sweep.csv", index=False)
    rp.write_text(json.dumps(res, indent=2, default=_json))
    return res


# ----------------------------------------------------------------------------- deliverable: ablation table
LABELS = {"baseline": "1. Baseline (CE, no heavy aug)", "wce": "2. + Weighted CE", "wce_aug": "3. + WCE + heavy aug",
          "facenet_triplet": "4. FaceNet ResNet50 + Triplet (128-d)",
          # v2 rows (only shown once their results exist)
          "wce_aug_v2": "5. WCE(sqrt)+LS+heavy_v2+GeM/stride1/BNNeck, val-cow selection",
          "facenet_triplet_sel": "6. FaceNet Triplet, val-cow selection only",
          "facenet_arcface_v2": "7. FaceNet ArcFace+Triplet v2 (128-d)",
          "facenet_ms_v2": "8. FaceNet Multi-Similarity+ArcFace v2 (128-d)"}


def _label(exp):
    if exp in LABELS:
        return LABELS[exp]
    if exp.endswith("_tta") and exp[:-4] in LABELS:
        return LABELS[exp[:-4]] + " + TTA"
    if exp.startswith("fusion_"):
        return "Fusion: " + exp[len("fusion_"):].replace("+", " + ")
    return exp


def _md(df):
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def build_ablation(metrics_dir, figures_dir, backbone="resnet50"):
    """Reads every *_results.json of `backbone` and writes week3_ablation_results.csv / .md (+ a bar chart).
    Week 3 rows first (fixed order), then v2 / TTA / fusion rows. Returns (open_df, closed_df)."""
    metrics_dir, figures_dir = Path(metrics_dir), Path(figures_dir)
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.1f}%"
    ci = lambda lo_hi: "n/a" if lo_hi is None else f"{100 * lo_hi[0]:.0f}-{100 * lo_hi[1]:.0f}%"
    found = {}
    for p in sorted(metrics_dir.glob("*_results.json"), key=lambda p: p.stat().st_mtime):
        r = json.loads(p.read_text())
        if r.get("backbone") == backbone and "open_test" in r:
            found[r["exp"]] = r
    order = [e for e in LABELS if e in found] + [e for e in found if e not in LABELS]
    rows = []
    for exp in order:
        r = found[exp]; o, c, v = r["open_test"], r["closed"], r["verif_test"]
        rows.append({"Experiment": _label(exp),
                     "Open Rank-1": o["top1"], "Open R1 95% CI": wilson_ci(o["top1"], o.get("n_query", 0)),
                     "Open Rank-5": o["top5"], "Open mAP": o.get("map", float("nan")), "Open Macro-F1": o["macro_f1"],
                     "Open Minority": o["minority_acc"], "ROC-AUC": v["roc_auc"], "EER": v["eer"],
                     "TAR@FAR1%": v["tar_at_far1pct"],
                     "Closed Top-1": c["top1"], "Closed T1 95% CI": wilson_ci(c["top1"], c.get("n_samples", 0)),
                     "Closed Top-5": c["top5"], "Closed Macro-F1": c["macro_f1"],
                     "Closed Minority": c["minority_acc"], "n minority photos": c.get("n_minority_samples", 0),
                     "Best Val Loss": r.get("best_val_loss", float("nan")), "Best epoch": r.get("best_epoch", 0),
                     "Selection": r.get("select_metric", "val_loss")})
    raw = pd.DataFrame(rows)
    raw.to_csv(metrics_dir / "week3_ablation_results.csv", index=False)
    if raw.empty:
        return raw, raw
    pct = ["Open Rank-1", "Open Rank-5", "Open mAP", "Open Macro-F1", "Open Minority", "ROC-AUC", "TAR@FAR1%",
           "Closed Top-1", "Closed Top-5", "Closed Macro-F1", "Closed Minority", "EER"]
    show = raw.copy()
    for c in pct:
        show[c] = show[c].map(f)
    for c in ("Open R1 95% CI", "Closed T1 95% CI"):
        show[c] = show[c].map(ci)
    show["Best Val Loss"] = show["Best Val Loss"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.3f}")
    A = show[["Experiment", "Open Rank-1", "Open R1 95% CI", "Open Rank-5", "Open mAP", "Open Macro-F1", "Open Minority",
              "ROC-AUC", "EER", "TAR@FAR1%", "Selection"]]
    B = show[["Experiment", "Closed Top-1", "Closed T1 95% CI", "Closed Top-5", "Closed Macro-F1", "Closed Minority",
              "n minority photos", "Best Val Loss", "Selection"]]
    md = ("# Week 3 ablation\n\n## A. Open-set: UNSEEN test cows (query photos matched to gallery photos, cosine similarity)\n"
          "Top-1 = Rank-1, Top-5 = Rank-5. Minority = test cows with fewer than 10 photos. 95% CI = Wilson interval over "
          "query photos: rows whose intervals overlap heavily are not reliably different.\n\n" + _md(A) +
          "\n\n## B. Closed-set: SEEN cows, held-out photos (classification over the 170 training cows)\n"
          "Minority = cows with fewer than 5 fit images (see 'n minority photos'). Rows selected with 'val_loss' chose "
          "their epoch on these same held-out photos, so their closed-set numbers are optimistically biased; rows "
          "selected on validation cows ('val_combo' etc.) are not.\n\n" + _md(B) +
          "\n\n*Best Val Loss*: classifiers = unweighted cross-entropy on held-out photos of seen cows; FaceNet = batch-hard "
          "triplet loss (margin 0.3) on the unseen validation cows. The two are different quantities, so compare within a method only.\n")
    (metrics_dir / "week3_ablation_results.md").write_text(md)
    plot_ablation(raw, figures_dir / "week3_ablation.png")
    return A, B
