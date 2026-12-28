"""Focal loss and the focal + dice combination used for training."""
from __future__ import annotations

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class FocalLoss(nn.Module):
    """Binary focal loss, applied to logits."""

    def __init__(self, alpha: float = 0.9, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction="none"
        )
        pt = torch.exp(-bce)
        loss = self.alpha * (1 - pt) ** self.gamma * bce
        return loss.mean()


class FocalDiceLoss(nn.Module):
    """``focal_weight * focal + dice_weight * dice``, both from logits."""

    def __init__(
        self,
        focal_weight: float = 0.2,
        dice_weight: float = 0.8,
        alpha: float = 0.9,
        gamma: float = 2.0,
    ):
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return (
            self.focal_weight * self.focal(logits, targets)
            + self.dice_weight * self.dice(logits, targets)
        )
