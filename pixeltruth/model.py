"""The copy-move segmentation model."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch.nn as nn

from . import config


def build_model(
    encoder_name: str = config.ENCODER,
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    """UNet++ with an EfficientNet-B4 encoder, one logit channel per pixel.

    ``encoder_weights=None`` is what inference uses: the trained checkpoint
    already carries the encoder weights.
    """
    return smp.UnetPlusPlus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,
    )
