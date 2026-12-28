"""Copy-move localization on a single image.

    python -m pixeltruth.inference --image forged.jpg --weights best_model.pth

Writes ``<name>_mask.png`` (white = detected region, original resolution) and
``<name>_overlay.png`` (the same region tinted red on the image).
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import torch

from . import config
from .model import build_model
from .visualize import overlay_mask


def load_model(weights_path: str, device: str):
    """Load a trained copy-move checkpoint. The encoder weights come from it."""
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"weights not found: {weights_path}. The checkpoints are not in the "
            "repository; see the Weights section of the README."
        )
    model = build_model(encoder_weights=None)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def preprocess(image_bgr: np.ndarray, image_size: int = config.IMG_SIZE) -> torch.Tensor:
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (image_size, image_size))
    image = image.astype(np.float32) / 255.0
    image = (image - np.array(config.MEAN, np.float32)) / np.array(config.STD, np.float32)
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image).unsqueeze(0)


@torch.no_grad()
def predict(image_bgr: np.ndarray, model, device: str,
            threshold: float = config.INFERENCE_THRESHOLD):
    """Return ``(prob_map, mask)``; the mask is at the input resolution.

    The probability map is 384 x 384, the mask is resized back to the size of
    the image that was passed in.
    """
    h, w = image_bgr.shape[:2]
    tensor = preprocess(image_bgr).to(device)
    prob_map = torch.sigmoid(model(tensor)).squeeze().cpu().numpy()

    binary = (prob_map > threshold).astype(np.uint8) * 255
    mask = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)
    return prob_map, mask


def predict_mask(image_path: str, model, device: str,
                 threshold: float = config.INFERENCE_THRESHOLD) -> np.ndarray:
    """Just the binary mask at the original resolution."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"could not read image: {image_path}")
    return predict(image, model, device, threshold)[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", action="append", required=True,
                   help="image to analyse; repeat the flag for several images")
    p.add_argument("--weights", default=config.DEFAULT_WEIGHTS,
                   help="path to the copy-move checkpoint (default: best_model.pth)")
    p.add_argument("--threshold", type=float, default=config.INFERENCE_THRESHOLD,
                   help="probability threshold for the mask (default: 0.10)")
    p.add_argument("--out-dir", default="outputs", help="where results are written")
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    p.add_argument("--no-overlay", action="store_true",
                   help="write only the mask, not the red overlay")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(args.weights, device)
    os.makedirs(args.out_dir, exist_ok=True)

    for path in args.image:
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(f"could not read image: {path}")

        prob_map, mask = predict(image, model, device, args.threshold)
        stem = os.path.splitext(os.path.basename(path))[0]

        mask_path = os.path.join(args.out_dir, f"{stem}_mask.png")
        cv2.imwrite(mask_path, mask)

        covered = float((mask > 0).mean())
        print(f"{path}: {covered * 100:.2f}% of pixels above threshold {args.threshold}")
        print(f"  mask: {mask_path}")

        if not args.no_overlay:
            overlay_path = os.path.join(args.out_dir, f"{stem}_overlay.png")
            cv2.imwrite(overlay_path, overlay_mask(image, mask))
            print(f"  overlay: {overlay_path}")


if __name__ == "__main__":
    main()
