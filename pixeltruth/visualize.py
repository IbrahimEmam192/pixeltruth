"""Figures for predictions: the four-panel plot and the red overlay."""
from __future__ import annotations

import cv2
import numpy as np

from . import config


def overlay_mask(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.6,
    color: tuple = (0, 0, 255),
) -> np.ndarray:
    """Tint the predicted region red on a copy of the image."""
    out = image_bgr.copy()
    region = mask > 0
    tint = np.zeros_like(out)
    tint[:] = color
    out[region] = (out[region] * (1 - alpha) + tint[region] * alpha).astype(np.uint8)
    return out


def plot_prediction(
    image_rgb: np.ndarray,
    prob_map: np.ndarray,
    mask: np.ndarray | None = None,
    threshold: float = config.INFERENCE_THRESHOLD,
    out_path: str | None = None,
):
    """Image / ground truth / probability map / overlay, as in the notebook.

    ``image_rgb`` is the un-normalised image at 384 x 384, ``prob_map`` the
    sigmoid output at the same size, ``mask`` the ground-truth mask if there
    is one.
    """
    import matplotlib.pyplot as plt

    binary = (prob_map > threshold).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    axes[0].imshow(image_rgb)
    axes[0].set_title("Image")
    if mask is not None:
        axes[1].imshow(mask.squeeze(), cmap="gray")
        axes[1].set_title("GT Mask")
    else:
        axes[1].axis("off")
    im = axes[2].imshow(prob_map, cmap="jet")
    axes[2].set_title("Probability Map")
    fig.colorbar(im, ax=axes[2])
    axes[3].imshow(image_rgb)
    axes[3].imshow(binary, cmap="Reds", alpha=0.6)
    axes[3].set_title("Forgery Overlay")

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return out_path
    return fig
