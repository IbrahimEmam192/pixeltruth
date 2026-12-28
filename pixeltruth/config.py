"""Paths and hyper-parameters used by the copy-move model.

Dataset locations default to the Kaggle input paths the notebook ran on and
can be overridden with the training CLI flags or the environment variables
below.
"""
from __future__ import annotations

import os

IMG_SIZE = 384
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

ENCODER = "efficientnet-b4"

# DEFACTO copy-move subset on Kaggle:
# https://www.kaggle.com/datasets/defactodataset/defactocopymove
DEFAULT_IMG_DIR = os.environ.get(
    "PIXELTRUTH_IMG_DIR",
    "/kaggle/input/datasets/defactodataset/defactocopymove/copymove_img/img",
)
DEFAULT_MASK_DIR = os.environ.get(
    "PIXELTRUTH_MASK_DIR",
    "/kaggle/input/datasets/defactodataset/defactocopymove/copymove_annotations/probe_mask",
)

# A ground-truth mask pixel counts as tampered at or above this grey value.
MASK_THRESHOLD = 200

# Probability threshold for the Dice / IoU numbers reported in the README.
METRIC_THRESHOLD = 0.05

# Probability threshold used by inference.py. The notebook found that a low
# threshold is needed to avoid empty masks.
INFERENCE_THRESHOLD = 0.10

DEFAULT_WEIGHTS = "best_model.pth"
