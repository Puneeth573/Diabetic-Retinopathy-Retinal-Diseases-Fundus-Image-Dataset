"""Hybrid ConvNeXt-T / Swin V2-T models with layer-level improvements for the fundus notebooks.

ConvNeXt-T and Swin V2-T share channel widths (96, 192, 384, 768) and strides (4, 8, 16, 32), so stages can be swapped:

    stem + stage 1 (ConvNeXt, 96 @ 56x56) -> stage 2 (ConvNeXt, 192 @ 28x28)      local lesion detail (convolutions)
      -> LayerNorm adapter -> Swin V2 patch-merging + stage 3 (384 @ 14x14) -> Swin V2 patch-merging + stage 4 (768 @ 7x7)
                                                                              global context (shifted-window attention)
Switchable improvements (see VARIANTS):
    swin  : use Swin V2 stages 3-4 instead of ConvNeXt stages 3-4
    msf   : multi-scale fusion head - GeM-pooled stage 2 + 3 + 4 features concatenated (small lesions reach the classifier)
    cbam  : residual CBAM (channel + spatial attention) after ConvNeXt stages 1 and 2 (gate initialised to identity)
    ord   : ordinal-aware loss on the DR grades (extra cost for predicting a distant grade), see OrdinalCE

Importing this module registers the variants in `models.REGISTRY`; each takes an RGB batch in [0, 1] and returns logits.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

import models
from models import Wrapped, IMAGENET_MEAN, IMAGENET_STD

# ------------------------------------------------------------------ building blocks
class GeM(nn.Module):
    """Generalised-mean pooling (p learned, init 3): between average (p=1) and max (p->inf) pooling, so small bright
    lesions are not averaged away."""
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p, self.eps = nn.Parameter(torch.tensor(float(p))), eps

    def forward(self, x):                                   # (B, C, H, W) -> (B, C)
        x = x.float().clamp(min=self.eps).pow(self.p)
        return F.adaptive_avg_pool2d(x, 1).flatten(1).pow(1.0 / self.p)


class CBAM(nn.Module):
    """Channel + spatial attention (Woo et al., 2018) as a residual gate: x * (1 + gamma * ca * sa), gamma = 0 at init,
    so the pre-trained features are unchanged at the start of fine-tuning."""
    def __init__(self, c, r=16, k=7):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(c, c // r, 1), nn.ReLU(inplace=True), nn.Conv2d(c // r, c, 1))
        self.spatial = nn.Conv2d(2, 1, k, padding=k // 2)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        y = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([y.mean(1, keepdim=True), y.amax(1, keepdim=True)], 1)))
        return x * (1 + self.gamma * ca * sa)


class HybridNet(nn.Module):
    def __init__(self, num_classes, swin=True, msf=True, cbam=True, drop=0.1):
        super().__init__()
        cn = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1).features   # stem,s1,down,s2,down,s3,down,s4
        self.s1 = nn.Sequential(cn[0], cn[1])                    # (B, 96, 56, 56)
        self.s2 = nn.Sequential(cn[2], cn[3])                    # (B, 192, 28, 28)
        self.att1 = CBAM(96) if cbam else nn.Identity()
        self.att2 = CBAM(192) if cbam else nn.Identity()
        self.swin = swin
        self.cam_channels_last = swin                            # for Grad-CAM: stage-4 output layout
        if swin:
            sw = tvm.swin_v2_t(weights=tvm.Swin_V2_T_Weights.IMAGENET1K_V1).features   # embed,s1,merge,s2,merge,s3,merge,s4
            self.adapt = nn.LayerNorm(192)                       # match the scale Swin's patch-merging expects
            self.s3 = nn.Sequential(sw[4], sw[5])                # channels-last (B, 14, 14, 384)
            self.s4 = nn.Sequential(sw[6], sw[7])                # channels-last (B, 7, 7, 768)
        else:
            self.s3 = nn.Sequential(cn[4], cn[5])                # (B, 384, 14, 14)
            self.s4 = nn.Sequential(cn[6], cn[7])                # (B, 768, 7, 7)
        self.msf = msf
        dims = (192, 384, 768) if msf else (768,)
        self.pool = GeM()
        self.head = nn.Sequential(nn.LayerNorm(sum(dims)), nn.Dropout(drop), nn.Linear(sum(dims), num_classes))

    def forward(self, x):
        f1 = self.att1(self.s1(x))
        f2 = self.att2(self.s2(f1))
        if self.swin:
            f3 = self.s3(self.adapt(f2.permute(0, 2, 3, 1)))
            f4 = self.s4(f3)
            f3, f4 = f3.permute(0, 3, 1, 2), f4.permute(0, 3, 1, 2)
        else:
            f3 = self.s3(f2); f4 = self.s4(f3)
        feats = [f2, f3, f4] if self.msf else [f4]
        return self.head(torch.cat([self.pool(f) for f in feats], 1))


# ------------------------------------------------------------------ ordinal-aware loss
# DR severity order of the 13 classes (indices as in the dataset): Mild < Moderate < Severe < Very Severe NPDR < Proliferate < Advanced PDR
DR_GRADE = {2: 1, 3: 2, 4: 3, 12: 4, 5: 5, 11: 6}
NON_DR_COST = 3.0            # a DR image predicted as a non-DR condition costs as much as being 3 grades off


class OrdinalCE(nn.Module):
    """Class-weighted cross-entropy + lam * expected severity-distance for DR images:  sum_k p_k * C[y, k],
    C[y, k] = |grade(y) - grade(k)| for DR classes and NON_DR_COST for a non-DR prediction. Non-DR images use CE only."""
    def __init__(self, weight, num_classes=13, lam=0.5):
        super().__init__()
        self.ce, self.lam = nn.CrossEntropyLoss(weight=weight), lam
        C = torch.zeros(num_classes, num_classes)
        for y, gy in DR_GRADE.items():
            C[y, :] = NON_DR_COST
            for k, gk in DR_GRADE.items():
                C[y, k] = abs(gy - gk)
        self.register_buffer("cost", C)
        self.register_buffer("is_dr", torch.tensor([i in DR_GRADE for i in range(num_classes)]))

    def forward(self, logits, y):
        loss = self.ce(logits, y)
        m = self.is_dr[y]
        if m.any():
            p = torch.softmax(logits[m].float(), 1)
            loss = loss + self.lam * (p * self.cost[y[m]]).sum(1).mean()
        return loss


# ------------------------------------------------------------------ registry
# key: (display, swin, msf, cbam)
VARIANTS = {
    "hyb_msf":      ("ConvNeXt-T + multi-scale GeM head",                       False, True,  False),
    "hyb_cs":       ("Hybrid ConvNeXt-T -> Swin V2-T",                          True,  False, False),
    "hyb_cs_msf":   ("Hybrid ConvNeXt-T -> Swin V2-T + multi-scale GeM head",   True,  True,  False),
    "hyb_full":     ("Hybrid ConvNeXt->Swin V2 + multi-scale head + CBAM",      True,  True,  True),
    "hyb_full_ord": ("Hybrid ConvNeXt->Swin V2 + multi-scale head + CBAM + ordinal loss", True, True, True),
}
for _k, (_disp, _sw, _ms, _cb) in VARIANTS.items():
    models.REGISTRY[_k] = (_disp, "Hybrid", 1e-4,
                           (lambda n, sw=_sw, ms=_ms, cb=_cb: Wrapped(HybridNet(n, sw, ms, cb), IMAGENET_MEAN, IMAGENET_STD)))
