"""Train the copy-move localizer.

    python -m pixeltruth.train --img-dir /path/to/img --mask-dir /path/to/probe_mask

Defaults follow the run reported in the README: 20 epochs, batch 8, AdamW at
3e-4, focal + dice loss, checkpoint kept at the lowest training loss.
"""
from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .dataset import CopyMoveDataset, build_pairs, split_pairs
from .losses import FocalDiceLoss
from .metrics import evaluate
from .model import build_model


def resolve_device(choice: str = "auto") -> str:
    if choice != "auto":
        return choice
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--img-dir", default=config.DEFAULT_IMG_DIR,
                   help="directory of forged images (default: Kaggle input path)")
    p.add_argument("--mask-dir", default=config.DEFAULT_MASK_DIR,
                   help="directory of ground-truth masks (default: Kaggle input path)")
    p.add_argument("--out-dir", default="weights", help="where checkpoints are written")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--val-size", type=float, default=0.2)
    p.add_argument("--train-fraction", type=float, default=0.7,
                   help="subsample of the training split (1.0 uses all of it)")
    p.add_argument("--val-fraction", type=float, default=0.7,
                   help="subsample of the validation split (1.0 uses all of it)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", help="auto, cpu or cuda")
    return p.parse_args(argv)


def train(args) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    pairs = build_pairs(args.img_dir, args.mask_dir)
    train_df, val_df = split_pairs(
        pairs,
        val_size=args.val_size,
        train_fraction=args.train_fraction,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(f"pairs: {len(pairs)} | train: {len(train_df)} | val: {len(val_df)}")

    train_loader = DataLoader(
        CopyMoveDataset(train_df), batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        CopyMoveDataset(val_df), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers,
    )

    model = build_model(encoder_weights="imagenet").to(device)
    criterion = FocalDiceLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_path = os.path.join(args.out_dir, "best_model.pth")
    best_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for imgs, masks in train_loader:
            imgs = imgs.float().to(device)
            masks = masks.float().to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            running += loss.item()

        train_loss = running / len(train_loader)
        print(f"Epoch {epoch + 1} | Loss: {train_loss:.4f}")

        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(model.state_dict(), best_path)

    final_path = os.path.join(args.out_dir, "model.pth")
    torch.save(model.state_dict(), final_path)

    metrics = evaluate(model, val_loader, device)
    print(f"Mean Dice: {metrics['dice']:.4f}")
    print(f"Mean IoU: {metrics['iou']:.4f}")
    print(f"saved: {best_path}, {final_path}")
    return {"train_pairs": len(train_df), "val_pairs": len(val_df), **metrics}


def main(argv=None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
