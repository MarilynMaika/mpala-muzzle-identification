"""MPALA Week 3 - evaluation metrics and figures.

closed-set  : classification_metrics()   Top-1 / Top-5 / macro-F1 / minority-class accuracy on seen cows.
open-set    : open_set_eval()            gallery-query identification on unseen cows (rank-1/5, macro-F1, minority acc).
verification: verification_metrics()     ROC-AUC, EER and TAR@FAR=1% over all same-cow / different-cow pairs.
All retrieval uses cosine similarity of L2-normalised features; a cow's score is its best-matching gallery photo.
v2: test-time augmentation in extract(tta=...), mAP in open_set_eval, Wilson 95% CIs, feature-level score fusion.
"""
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve
from tqdm.auto import tqdm


# ----------------------------------------------------------------------------- feature extraction
DEFAULT_TTA = ("orig", "crop90", "dark", "bright")


def _tta_view(x, view):
    """x: normalised batch (B,3,H,W). Photometric views are applied in [0,1] pixel space, then re-normalised."""
    if view == "orig":
        return x
    if view == "hflip":                      # only meaningful if the model was trained with flips (not recommended)
        return x.flip(-1)
    H, W = x.shape[-2:]
    if view.startswith("crop"):              # 'crop90' = central 90% re-sized to full size (mild zoom)
        f = int(view[4:]) / 100.0
        h, w = int(round(H * f)), int(round(W * f))
        t, l = (H - h) // 2, (W - w) // 2
        return torch.nn.functional.interpolate(x[..., t:t + h, l:l + w], size=(H, W), mode="bilinear",
                                               align_corners=False, antialias=True)
    if view in ("dark", "bright"):
        from mpala_w3_data import IMAGENET_MEAN, IMAGENET_STD
        m = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        s = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        k = 0.85 if view == "dark" else 1.15
        return (((x * s + m) * k).clamp(0, 1) - m) / s
    raise ValueError(view)


@torch.no_grad()
def extract(model, loader, device, amp=True, tta=None):
    """Run a model over a loader (eval mode). Returns dict(feats [L2-normalised], logits or None, labels).
    tta: None, or a tuple of view names (e.g. DEFAULT_TTA). Each view's feature is L2-normalised, the views are
    averaged and re-normalised; logits are averaged. Costs len(tta) forward passes, no retraining."""
    model.eval()
    views = tuple(tta) if tta else ("orig",)
    feats, logits, labels = [], [], []
    for x, y, _ in tqdm(loader, leave=False, desc="extract" + (f" tta x{len(views)}" if tta else "")):
        x = x.to(device, non_blocking=True)
        f_acc, l_acc = 0.0, None
        for v in views:
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                f, lg = model.extract(_tta_view(x, v))
            f_acc = f_acc + torch.nn.functional.normalize(f.float(), dim=1)
            if lg is not None:
                l_acc = lg.float() if l_acc is None else l_acc + lg.float()
        feats.append(torch.nn.functional.normalize(f_acc, dim=1).cpu())
        if l_acc is not None:
            logits.append((l_acc / len(views)).cpu())
        labels.append(y)
    return dict(feats=torch.cat(feats).numpy(), labels=torch.cat(labels).numpy(),
                logits=torch.cat(logits).numpy() if logits else None)


def fuse_features(fa, fb, alpha):
    """Score-level fusion as a feature: [sqrt(a)*fa, sqrt(1-a)*fb] has unit norm and its dot products equal
    a*cos_a + (1-a)*cos_b, so every retrieval / verification function can be reused unchanged."""
    return np.concatenate([np.sqrt(alpha) * fa, np.sqrt(1.0 - alpha) * fb], axis=1).astype(np.float32)


def wilson_ci(p, n, z=1.96):
    """95% Wilson interval for an accuracy p measured on n samples -> (low, high)."""
    if not n:
        return float("nan"), float("nan")
    c = p + z * z / (2 * n); r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); d = 1 + z * z / n
    return float((c - r) / d), float((c + r) / d)


# ----------------------------------------------------------------------------- scoring
def retrieval_scores(q_feats, g_feats, g_labels, num_classes):
    """(n_query, num_classes) score = max cosine similarity between the query and any gallery photo of that class."""
    sim = torch.from_numpy(q_feats) @ torch.from_numpy(g_feats).t()
    idx = torch.from_numpy(np.asarray(g_labels)).long().unsqueeze(0).expand_as(sim)
    scores = torch.full((sim.shape[0], num_classes), -2.0).scatter_reduce(1, idx, sim, reduce="amax", include_self=True)
    return scores.numpy()


def classification_metrics(scores, y, minority_cls=None):
    """scores (n, C), y (n,) ints. minority_cls: bool array over classes. Macro-F1 is over the classes present in y."""
    pred = scores.argmax(1)
    k5 = min(5, scores.shape[1])
    top5 = (np.argsort(-scores, 1)[:, :k5] == y[:, None]).any(1)
    top1 = pred == y
    m = {"top1": float(top1.mean()), "top5": float(top5.mean()),
         "macro_f1": float(f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0)),
         "minority_acc": float("nan"), "n_minority_samples": 0, "n_samples": int(len(y))}
    m["top1_ci95"] = wilson_ci(m["top1"], m["n_samples"])
    if minority_cls is not None and minority_cls[y].any():
        mm = minority_cls[y]
        m["minority_acc"], m["n_minority_samples"] = float(top1[mm].mean()), int(mm.sum())
    return m, pred


def mean_average_precision(q_feats, q_labels, g_feats, g_labels):
    """Image-level mAP: every gallery photo of the query's cow is a relevant item. Far less noisy than rank-1 on a
    36-cow split, so it is part of the v2 checkpoint-selection score."""
    sim = q_feats @ g_feats.T
    order = np.argsort(-sim, axis=1)
    rel = (np.asarray(g_labels)[order] == np.asarray(q_labels)[:, None]).astype(np.float64)
    n_rel = rel.sum(1)
    prec = np.cumsum(rel, 1) / np.arange(1, rel.shape[1] + 1)
    ap = (prec * rel).sum(1) / np.clip(n_rel, 1, None)
    return float(ap[n_rel > 0].mean()) if (n_rel > 0).any() else float("nan")


def open_set_eval(feats, df, label_map, minority_lt=10):
    """Gallery/query identification on UNSEEN animals. df has columns animal_id, role (aligned with feats).
    Minority cows = cows with fewer than `minority_lt` photos in total (their train-count is undefined: unseen)."""
    y = df.animal_id.map(label_map).to_numpy().astype(int)
    g, q = (df.role == "gallery").to_numpy(), (df.role == "query").to_numpy()
    C = len(label_map)
    scores = retrieval_scores(feats[q], feats[g], y[g], C)
    n_per = np.bincount(y, minlength=C)
    m, pred = classification_metrics(scores, y[q], minority_cls=n_per < minority_lt)
    m.update(n_cows=C, n_gallery=int(g.sum()), n_query=int(q.sum()), n_minority_cows=int((n_per < minority_lt).sum()),
             map=mean_average_precision(feats[q], y[q], feats[g], y[g]))
    m["top1_ci95"] = wilson_ci(m["top1"], m["n_query"])
    return m, y[q], pred


def verification_metrics(feats, labels):
    """All image pairs: positive = same cow. Returns ROC-AUC, EER and TAR at FAR = 1%."""
    sim = feats @ feats.T
    i, j = np.triu_indices(len(labels), k=1)
    same = (labels[i] == labels[j]).astype(int)
    s = sim[i, j]
    fpr, tpr, _ = roc_curve(same, s)
    fnr = 1 - tpr
    k = int(np.nanargmin(np.abs(fnr - fpr)))
    return {"roc_auc": float(roc_auc_score(same, s)), "eer": float((fpr[k] + fnr[k]) / 2),
            "tar_at_far1pct": float(np.interp(0.01, fpr, tpr)), "n_pos_pairs": int(same.sum()), "n_neg_pairs": int((1 - same).sum())}


# ----------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    import matplotlib.pyplot as plt
    return plt


def plot_curves(hist, path, title):
    """hist: DataFrame with epoch, train_loss, val_loss and optionally train_acc / val_acc / val_rank1."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist.epoch, hist.train_loss, label="train"); ax[0].plot(hist.epoch, hist.val_loss, label="validation")
    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    for col, lab in [("train_acc", "train acc"), ("val_acc", "held-out acc (seen cows)"), ("val_rank1", "val rank-1 (unseen cows)")]:
        if col in hist and hist[col].notna().any():
            ax[1].plot(hist.epoch, hist[col], label=lab)
    ax[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy", ylim=(0, 1.02)); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_confusion(y, pred, path, title, class_names=None, normalize=True):
    plt = _plt()
    C = int(max(y.max(), pred.max())) + 1 if class_names is None else len(class_names)
    cm = confusion_matrix(y, pred, labels=np.arange(C)).astype(float)
    if normalize:
        cm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set(xlabel="predicted cow", ylabel="true cow", title=title)
    if class_names is not None and C <= 40:
        ax.set_xticks(range(C)); ax.set_yticks(range(C))
        ax.set_xticklabels(class_names, rotation=90, fontsize=6); ax.set_yticklabels(class_names, fontsize=6)
    fig.colorbar(im, fraction=.046); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_class_weights(counts, weights, path):
    plt = _plt()
    counts, weights = np.asarray(counts), np.asarray(weights)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].hist(counts, bins=25, color="#4c78a8"); ax[0].set(xlabel="fit images per cow", ylabel="cows", title="Class frequency (fit set)")
    ax[1].scatter(counts, weights, s=14, color="#e45756"); ax[1].set(xlabel="fit images per cow", ylabel="WCE weight",
                                                                      title=f"Class weights {weights.min():.2f}-{weights.max():.2f} (mean 1.0)")
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def save_aug_grid(df, label_map, eval_tf, aug_tf, path, n_cows=6, n_aug=7, seed=42):
    """Row per cow: original crop (left) + n_aug random heavy-augmentation draws."""
    from PIL import Image
    from mpala_w3_data import denormalize
    plt = _plt()
    rng = np.random.default_rng(seed)
    cows = rng.choice(sorted(df.animal_id.unique()), n_cows, replace=False)
    fig, axes = plt.subplots(n_cows, n_aug + 1, figsize=(1.7 * (n_aug + 1), 1.8 * n_cows))
    for r, cow in enumerate(cows):
        p = df[df.animal_id == cow].path.iloc[0]
        with Image.open(p) as im:
            im = im.convert("RGB")
        tiles = [denormalize(eval_tf(im))] + [denormalize(aug_tf(im)) for _ in range(n_aug)]
        for c, t in enumerate(tiles):
            axes[r, c].imshow(t.permute(1, 2, 0).numpy()); axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title("original" if c == 0 else f"aug {c}", fontsize=8)
        axes[r, 0].text(-0.05, 0.5, str(cow), transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.suptitle("Heavy augmentation (train split only): ridge/bead pattern should stay recognisable", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_ablation(df, path):
    plt = _plt()
    cols = [c for c in ["Open Rank-1", "Open Rank-5", "Open Macro-F1", "Closed Top-1"] if c in df]
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(np.arange(len(df)) + i * w, df[c].astype(float), w, label=c)
    ax.set_xticks(np.arange(len(df)) + 0.4 - w / 2); ax.set_xticklabels(df["Experiment"], rotation=12, ha="right", fontsize=8)
    ax.set(ylabel="score", ylim=(0, 1.02), title="Week 3 ablation"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
