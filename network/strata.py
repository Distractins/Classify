"""STRATA: Scale-aware Tissue Representation Aggregation (experimental).

FPN-style lateral projections, channel-wise scale selection and residual
fusion are established ideas. This integration needs empirical validation.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ScaleFusion(nn.Module):
    def __init__(self, width=128, adaptive=True):
        super().__init__()
        self.selector = (nn.Sequential(nn.Linear(3 * width, width), nn.GELU(),
                                      nn.Linear(width, 3 * width)) if adaptive else None)
        self.width = width

    def forward(self, aligned):
        stack = torch.stack(aligned, dim=1)
        if self.selector is None:
            return stack.mean(1)
        descriptors = stack.mean((-2, -1)).flatten(1)
        weights = self.selector(descriptors).reshape(-1, 3, self.width).softmax(1)
        return (stack * weights[:, :, :, None, None]).sum(1)


class EfficientNetSTRATA(nn.Module):
    """Use stages3/5/8 at 224px: 40x28x28,112x14x14,1280x7x7.

    Fuse at14x14; preserve original final-stage GAP as a direct classifier path.
    No stain invariance is assumed or imposed by this architecture.
    """
    def __init__(self, backbone, adaptive=True, width=128):
        super().__init__()
        self.features = backbone.features
        self.laterals = nn.ModuleList([
            nn.Sequential(nn.Conv2d(channels, width, 1, bias=False),
                          nn.GroupNorm(8, width), nn.GELU())
            for channels in (40, 112, 1280)])
        self.fusion = ScaleFusion(width, adaptive)
        self.refine = nn.Sequential(nn.Conv2d(width, width, 3, padding=1, groups=width),
                                    nn.GELU(), nn.Conv2d(width, width, 1))
        self.project = nn.Linear(width, 1280)
        self.scale = nn.Parameter(torch.full((1, 1280), 0.1))
        self.classifier = nn.Sequential(backbone.classifier[0], nn.Linear(1280, 8))

    def forward(self, images):
        selected = []
        x = images
        for index, stage in enumerate(self.features):
            x = stage(x)
            if index in (3, 5, 8):
                selected.append(x)
        target = selected[1].shape[-2:]
        aligned = []
        for lateral, feature in zip(self.laterals, selected):
            feature = lateral(feature)
            if feature.shape[-2] >= target[0] and feature.shape[-1] >= target[1]:
                feature = F.adaptive_avg_pool2d(feature, target)
            else:
                feature = F.interpolate(feature, size=target, mode="bilinear", align_corners=False)
            aligned.append(feature)
        fused = self.fusion(aligned)
        correction = self.project((fused + self.refine(fused)).mean((-2, -1)))
        original = x.mean((-2, -1))
        return self.classifier(original + self.scale * correction)
