"""MPALA Week 3 - models and losses (v2: backward compatible with the Week 3 checkpoints).

ClassifierNet     : ImageNet-pretrained ResNet50 / VGG16_BN / WideResNet50 + custom FC head (baseline, WCE, WCE+aug).
                    v2 options: pool='gem', last_stride=1, neck='bnneck' (retrieval features taken after a BatchNorm).
FaceNetResNet50   : ResNet50 -> Linear(2048, 128) [-> BN] -> L2 normalisation (unit-norm 128-d biometric embedding).
                    v2 options: same pool/last_stride, emb_bn, and an optional angular-margin / proxy head
                    (id_loss='arcface' | 'cosface' | 'proxyanchor') trained jointly with (or instead of) a pair loss.
triplet_loss      : online batch-hard / semi-hard triplet loss on a P x K batch (margin 0.3).
multi_similarity_loss : Multi-Similarity loss (Wang et al., CVPR 2019) on the same P x K batches.
Every model has .param_groups(lr_backbone, lr_head) and .extract(x) -> (features_or_embedding, logits_or_None).
With the default arguments both networks are *identical* to Week 3, so the old .pth files load unchanged.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ----------------------------------------------------------------------------- backbone helpers
class GeM(nn.Module):
    """Generalised-mean pooling (Radenovic et al.). p=1 -> average pooling, p->inf -> max pooling. Learnable p.
    Better than average pooling for retrieval of local, high-frequency structure (beads / ridges).
    Computed in float32 so x**p cannot overflow under fp16 autocast."""

    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p, self.eps = nn.Parameter(torch.tensor(float(p))), eps

    def forward(self, x):
        p = self.p.clamp(1.0, 8.0)
        x = x.float().clamp(min=self.eps).pow(p)
        return F.adaptive_avg_pool2d(x, 1).pow(1.0 / p)          # (B, C, 1, 1); torchvision flattens afterwards


def _resnet(name, pretrained, pool="avg", last_stride=2):
    """torchvision ResNet50 / WideResNet50_2 with fc removed. last_stride=1 keeps layer4 at stride 16
    (300 px input -> 19x19 instead of 10x10 final map), the standard re-ID trick for fine-grained patterns."""
    if name == "resnet50":
        m = models.resnet50(weights=("IMAGENET1K_V2" if pretrained else None))
    elif name == "wide_resnet50_2":
        m = models.wide_resnet50_2(weights=("DEFAULT" if pretrained else None))
    else:
        raise ValueError(name)
    if last_stride == 1:
        m.layer4[0].conv2.stride = (1, 1)
        m.layer4[0].downsample[0].stride = (1, 1)
    if pool == "gem":
        m.avgpool = GeM()
    feat_dim = m.fc.in_features
    m.fc = nn.Identity()
    return m, feat_dim


def _bn_neck(dim):
    bn = nn.BatchNorm1d(dim)
    bn.bias.requires_grad_(False)          # BNNeck (Luo et al., "Bag of Tricks" re-ID): no shift, centred features
    nn.init.constant_(bn.weight, 1.0); nn.init.constant_(bn.bias, 0.0)
    return bn


# ----------------------------------------------------------------------------- classifier
class ClassifierNet(nn.Module):
    def __init__(self, name="resnet50", num_classes=170, pretrained=True, dropout=0.3, pool="avg", last_stride=2,
                 neck="none"):
        super().__init__()
        if name in ("resnet50", "wide_resnet50_2"):
            self.body, self.feat_dim = _resnet(name, pretrained, pool, last_stride)
        elif name == "vgg16_bn":
            m = models.vgg16_bn(weights=("DEFAULT" if pretrained else None))   # 300x300 is fine: adaptive pool -> 7x7
            self.body = nn.Sequential(m.features, m.avgpool, nn.Flatten(), *list(m.classifier.children())[:-1])
            self.feat_dim = 4096
        else:
            raise ValueError(name)
        self.name = name
        # BNNeck: retrieval uses the BN-normalised feature; post-ReLU pooled features are all >= 0, which squeezes
        # every cosine similarity into a narrow positive band and hurts open-set ranking / EER.
        self.neck = _bn_neck(self.feat_dim) if neck == "bnneck" else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.feat_dim, num_classes, bias=self.neck is None))

    def _feat(self, x):
        f = self.body(x)
        return self.neck(f.float()) if self.neck is not None else f

    def forward(self, x):
        return self.head(self._feat(x))

    def extract(self, x):
        f = self._feat(x)
        return f, self.head(f)

    def param_groups(self, lr_backbone, lr_head):
        head = list(self.head.parameters()) + (list(self.neck.parameters()) if self.neck is not None else [])
        return [{"params": self.body.parameters(), "lr": lr_backbone}, {"params": head, "lr": lr_head}]


# ----------------------------------------------------------------------------- margin / proxy heads
class MarginHead(nn.Module):
    """Class-weight matrix on the unit sphere used as
       'arcface'    : additive angular margin  s*cos(theta_y + m)       (Deng et al. 2019)
       'cosface'    : additive cosine margin   s*(cos(theta_y) - m)     (Wang et al. 2018)
       'proxyanchor': Proxy-Anchor loss with the same weights as proxies (Kim et al. 2020; alpha=s, delta=m)
    Only used for training and closed-set logits; open-set retrieval always uses the embedding itself."""

    def __init__(self, emb_dim, num_classes, kind="arcface", s=30.0, m=0.30, label_smoothing=0.0):
        super().__init__()
        self.kind, self.s, self.m, self.ls = kind, float(s), float(m), float(label_smoothing)
        self.weight = nn.Parameter(torch.empty(num_classes, emb_dim))
        if kind == "proxyanchor":
            nn.init.kaiming_normal_(self.weight, mode="fan_out")
        else:
            nn.init.xavier_uniform_(self.weight)

    def cosine(self, emb):
        return F.normalize(emb.float(), dim=1) @ F.normalize(self.weight.float(), dim=1).t()

    def logits(self, emb):
        """Margin-free scaled cosine: used as closed-set class scores at evaluation time."""
        return self.s * self.cosine(emb)

    def forward(self, emb, labels, m=None):
        m = self.m if m is None else float(m)
        cos = self.cosine(emb).clamp(-1 + 1e-7, 1 - 1e-7)
        onehot = F.one_hot(labels, cos.shape[1]).bool()
        if self.kind == "proxyanchor":
            a, d = self.s, m
            pos_exp = torch.where(onehot, torch.exp(-a * (cos - d)), torch.zeros_like(cos))
            neg_exp = torch.where(~onehot, torch.exp(a * (cos + d)), torch.zeros_like(cos))
            with_pos = onehot.any(0)
            pos_term = torch.log1p(pos_exp.sum(0))[with_pos].sum() / with_pos.sum().clamp(min=1)
            neg_term = torch.log1p(neg_exp.sum(0)).sum() / cos.shape[1]
            return pos_term + neg_term
        if self.kind == "arcface":
            sin = torch.sqrt(1.0 - cos * cos)
            phi = cos * math.cos(m) - sin * math.sin(m)
            phi = torch.where(cos > math.cos(math.pi - m), phi, cos - math.sin(math.pi - m) * m)   # keep monotonic
        elif self.kind == "cosface":
            phi = cos - m
        else:
            raise ValueError(self.kind)
        return F.cross_entropy(self.s * torch.where(onehot, phi, cos), labels, label_smoothing=self.ls)


# ----------------------------------------------------------------------------- embedding network
class FaceNetResNet50(nn.Module):
    """FaceNet-style embedding network: output has ||f(x)||_2 = 1.
    Defaults reproduce Week 3 exactly (keys backbone.* / embed.*). v2 adds GeM, last-stride 1, a BN on the embedding
    and an optional MarginHead (`id_loss`) whose class weights act as learned per-cow proxies."""

    def __init__(self, embedding_dim=128, pretrained=True, backbone="resnet50", pool="avg", last_stride=2, emb_bn=False,
                 id_loss="none", num_classes=0, s=30.0, m=0.30, label_smoothing=0.0):
        super().__init__()
        self.backbone, in_f = _resnet(backbone, pretrained, pool, last_stride)
        self.embed, self.embedding_dim = nn.Linear(in_f, embedding_dim), embedding_dim
        self.embed_bn = nn.BatchNorm1d(embedding_dim) if emb_bn else None
        self.margin_head = (MarginHead(embedding_dim, num_classes, id_loss, s, m, label_smoothing)
                            if id_loss in ("arcface", "cosface", "proxyanchor") else None)

    def forward(self, x):
        e = self.embed(self.backbone(x))
        if self.embed_bn is not None:
            e = self.embed_bn(e.float())
        return F.normalize(e.float(), p=2, dim=1)     # float32 so AMP rounding never breaks the unit norm

    def extract(self, x):
        e = self.forward(x)
        return e, (self.margin_head.logits(e) if self.margin_head is not None else None)

    def param_groups(self, lr_backbone, lr_head, lr_proxy=None):
        head = list(self.embed.parameters()) + (list(self.embed_bn.parameters()) if self.embed_bn is not None else [])
        groups = [{"params": self.backbone.parameters(), "lr": lr_backbone}, {"params": head, "lr": lr_head}]
        if self.margin_head is not None:
            groups.append({"params": self.margin_head.parameters(), "lr": lr_proxy or lr_head, "weight_decay": 0.0})
        return groups


# ----------------------------------------------------------------------------- pair losses
def triplet_loss(emb, labels, margin=0.3, mining="hard"):
    """Online triplet loss on unit-norm embeddings.
    mining='hard'     : hardest positive and hardest negative of every anchor (batch-hard).
    mining='semihard' : hardest positive; negative = closest one that is farther than the positive (falls back to the
                        hardest negative if none). Gentler - used for the first epochs so training does not collapse.
    Returns (loss, fraction of anchors whose triplet still violates the margin)."""
    emb = emb.float()
    d = torch.sqrt(torch.clamp(2.0 - 2.0 * emb @ emb.t(), min=1e-12))       # Euclidean distance on the unit sphere
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos, neg = same & ~eye, ~same
    valid = pos.any(1) & neg.any(1)
    d_ap = (d * pos).max(1).values
    d_an_hard = torch.where(neg, d, torch.full_like(d, 1e9)).min(1).values
    if mining == "semihard":
        farther = neg & (d > d_ap[:, None])
        d_semi = torch.where(farther, d, torch.full_like(d, 1e9)).min(1).values
        d_an = torch.where(farther.any(1), d_semi, d_an_hard)
    else:
        d_an = d_an_hard
    losses = F.relu(d_ap - d_an + margin)[valid]
    if losses.numel() == 0:
        return emb.sum() * 0.0, 0.0
    return losses.mean(), (losses > 0).float().mean().item()


def multi_similarity_loss(emb, labels, alpha=2.0, beta=50.0, lam=0.5, eps=0.1):
    """Multi-Similarity loss with its pair mining, on cosine similarities of unit-norm embeddings.
    Uses *all* informative pairs of the P x K batch instead of one triplet per anchor, which matters when each cow has
    only ~13 training photos. Returns (loss, fraction of anchors with at least one mined pair)."""
    emb = emb.float()
    sim = emb @ emb.t()
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos, neg = same & ~eye, ~same
    big = torch.full_like(sim, float("inf"))
    min_pos = torch.where(pos, sim, big).min(1, keepdim=True).values
    max_neg = torch.where(neg, sim, -big).max(1, keepdim=True).values
    pos_m = pos & (sim - eps < max_neg)                  # hard positives
    neg_m = neg & (sim + eps > min_pos)                  # hard negatives
    ninf = torch.full_like(sim, float("-inf"))
    zero = torch.zeros(len(labels), 1, device=emb.device)
    pos_l = torch.logsumexp(torch.cat([zero, torch.where(pos_m, -alpha * (sim - lam), ninf)], 1), 1) / alpha
    neg_l = torch.logsumexp(torch.cat([zero, torch.where(neg_m, beta * (sim - lam), ninf)], 1), 1) / beta
    active = pos_m.any(1) | neg_m.any(1)
    valid = pos.any(1) & neg.any(1)
    if not valid.any():
        return emb.sum() * 0.0, 0.0
    return (pos_l + neg_l)[valid].mean(), active[valid].float().mean().item()
