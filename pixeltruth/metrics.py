"""Dice and IoU for binary masks."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config


def dice_score(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = (pred > config.METRIC_THRESHOLD).float()
    intersection = (pred * target).sum()
    return (2 * intersection + 1e-6) / (pred.sum() + target.sum() + 1e-6)


def iou_score(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = (pred > config.METRIC_THRESHOLD).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + 1e-6) / (union + 1e-6)


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: str) -> dict:
    """Mean Dice and mean IoU over a loader, as printed by the notebook."""
    model.eval()
    dice_list, iou_list = [], []
    for imgs, masks in loader:
        imgs = imgs.float().to(device)
        masks = masks.float().to(device)
        preds = torch.sigmoid(model(imgs))
        dice_list.append(dice_score(preds, masks).item())
        iou_list.append(iou_score(preds, masks).item())
    return {
        "dice": float(np.mean(dice_list)),
        "iou": float(np.mean(iou_list)),
        "batches": len(dice_list),
    }
