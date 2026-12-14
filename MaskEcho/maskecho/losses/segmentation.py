"""训练几何分割器的区域与像素损失。"""

from __future__ import annotations

from torch.nn import functional as F


def segmentation_loss(logits, masks, sectors):
    logits = logits.float()
    axes = (1, 2, 3)
    count = sectors.sum(axes).clamp_min(1)
    bce = (F.binary_cross_entropy_with_logits(logits, masks, reduction="none") * sectors).sum(axes) / count
    probability = logits.sigmoid() * sectors
    target = masks * sectors
    dice_loss = 1 - (2 * (probability * target).sum(axes) + 1e-6) / (
        probability.sum(axes) + target.sum(axes) + 1e-6
    )
    return (bce + dice_loss).mean(), bce.mean(), dice_loss.mean()
