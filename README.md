# PixelTruth

Detection and localization of image forgery: one model finds the duplicated region in a copy-move forgery, the other decides whether an image has been spliced.

Graduation project, Faculty of Computers and Artificial Intelligence, Benha University, 2026 (Department of Cybersecurity and Digital Forensics).

## What the project detects

- **Copy-move forgery**: a region copied and pasted inside the same image, usually to duplicate an object or cover something. The model returns a pixel mask of the tampered region.
- **Splicing**: a region taken from another image and pasted into this one. The model returns a real / fake decision for the whole image.

Both models are trained on the DEFACTO dataset. The project's desktop application (Tkinter) ran these models and the result analysis; the application source is not part of this repository. What is here: the copy-move training notebook, the same code as Python modules, the inference function with a CLI, and the result images and metrics of both models.

## Results

### Copy-move localization: UNet++ with an EfficientNet-B4 encoder

| | |
|---|---|
| Model | `smp.UnetPlusPlus`, `efficientnet-b4` encoder pre-trained on ImageNet, 1 output channel |
| Input | 384 x 384 RGB, ImageNet normalization |
| Loss | `0.2 * Focal(alpha=0.9, gamma=2) + 0.8 * Dice` |
| Optimizer | AdamW, lr 3e-4, weight decay 1e-4, 20 epochs, batch size 8 |
| Data | 18,194 DEFACTO copy-move image/mask pairs; the run used 70% of an 80/20 split, so 10,188 train and 2,547 validation pairs |
| **Mean Dice** | **0.647** |
| **Mean IoU** | **0.511** |

Dice and IoU are measured per batch on the validation loader, with a 0.05 probability threshold, and averaged.

Training loss over the 20 epochs, from 0.5240 to 0.1588:

![Training loss per epoch](assets/copy-move/training-loss.png)

A single prediction: the image, the ground-truth mask, the probability map and the red overlay.

![Probability map and overlay](assets/copy-move/probability-map.png)

Four validation images from the result set. Each grid is the image, the ground-truth mask, the predicted mask and the prediction over the image in red; the IoU of that image is printed top-left.

| | |
|---|---|
| <img src="assets/copy-move/qualitative/0_000000005832.tif_grid.png" width="380" alt="Copy-move prediction, IoU 0.954"> | <img src="assets/copy-move/qualitative/1_000000142557.tif_grid.png" width="380" alt="Copy-move prediction, IoU 0.965"> |
| <img src="assets/copy-move/qualitative/2_000000100711.tif_grid.png" width="380" alt="Copy-move prediction, IoU 0.950"> | <img src="assets/copy-move/qualitative/4_000000556091.tif_grid.png" width="380" alt="Copy-move prediction, IoU 0.962"> |

### Splicing detection: EfficientNet-B4 classifier

Binary real / fake classification at 380 x 380, ImageNet normalization, split 7,000 train / 1,500 validation / 1,500 test.

| Epoch | Val accuracy | Val F1 | Test accuracy | Test F1 | Test AUC |
|---|---|---|---|---|---|
| 15 (best) | 0.8373 | 0.8395 | 0.8360 | 0.8353 | 0.9142 |

![Training curves](assets/splicing/training-curves.png)

Confusion matrix on the 1,500 test images and the ROC curve:

![Test evaluation](assets/splicing/test-evaluation.png)

A splicing prediction: the classifier labels this image `Fake`, with P(fake) = 0.639 and P(real) = 0.361.

![Splicing prediction](assets/splicing/sample.png)

The classifier's saved metadata is in [assets/splicing/model_metadata.json](assets/splicing/model_metadata.json). Its training script is not part of this repository; the metadata, curves and evaluation above come from that model's own run.

## Repository layout

```
.
├── pixeltruth/
│   ├── config.py        # sizes, normalization, dataset paths, thresholds
│   ├── dataset.py       # pairing images with masks, the split, the Dataset
│   ├── losses.py        # FocalLoss and the focal + dice combination
│   ├── model.py         # UNet++ / EfficientNet-B4
│   ├── metrics.py       # Dice, IoU, evaluate()
│   ├── train.py         # training loop with a CLI
│   ├── inference.py     # predict_mask() and a CLI
│   └── visualize.py     # four-panel figure and red overlay
├── notebooks/
│   └── copymove_unetplusplus_efficientnet_b4.ipynb   # the notebook as it was run
├── assets/
│   ├── copy-move/       # training loss, probability map, qualitative grids
│   └── splicing/        # training curves, test evaluation, metadata, samples
├── requirements.txt
└── README.md
```

The notebook in `notebooks/` is the original Kaggle run, kept for reference. `pixeltruth/` is the same code split into modules, with the dataset paths moved out of the cells.

## Setup

Python 3.12 was used for training. In a fresh environment:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`segmentation-models-pytorch` is pinned to 0.5.0, the version the notebook reports. The other pins are recent versions; the exact versions in the Kaggle image the notebook ran on were not recorded, so relax them if pip reports a conflict.

## Data

Copy-move subset of DEFACTO on Kaggle: <https://www.kaggle.com/datasets/defactodataset/defactocopymove>

Download it and keep the two folders it provides:

```
copymove_img/img/<name>.tif                 # forged images
copymove_annotations/probe_mask/<name>.jpg  # ground-truth masks, same stem
```

The paths default to the Kaggle input directories the notebook ran on and can be set three ways, in order of precedence: the `--img-dir` / `--mask-dir` flags, the `PIXELTRUTH_IMG_DIR` / `PIXELTRUTH_MASK_DIR` environment variables, or the defaults in `pixeltruth/config.py`.

## Training the copy-move model

```bash
python -m pixeltruth.train \
  --img-dir /path/to/copymove_img/img \
  --mask-dir /path/to/copymove_annotations/probe_mask \
  --out-dir weights
```

It prints the pair counts, the loss per epoch, and the mean Dice and IoU on the validation split, then writes `weights/best_model.pth` (lowest training loss) and `weights/model.pth` (end of the run). Pass `--train-fraction 1.0 --val-fraction 1.0` to train on the whole split instead of the 70% subsample the reported run used.

## Inference

```bash
python -m pixeltruth.inference \
  --image forged.jpg \
  --weights best_model.pth \
  --out-dir outputs
```

`--image` can be repeated. For each image the CLI writes `outputs/<name>_mask.png` (white where the model found tampering, at the original resolution) and `outputs/<name>_overlay.png` (the same region tinted red), and prints how much of the image is covered.

The mask threshold defaults to 0.10. In the notebook a low threshold was needed, because a 0.5 threshold produced empty masks: the sigmoid output of this model stays well below 0.5 over most of a forged region.

To use the function directly:

```python
from pixeltruth.inference import load_model, predict_mask

model = load_model("best_model.pth", device="cuda")
mask = predict_mask("forged.jpg", model, device="cuda", threshold=0.10)
```

`mask` is a `uint8` array of 0 and 255 at the size of the input image.

## Weights

The trained checkpoints are not in this repository: they are 75 to 223 MB each, over GitHub's 100 MB file limit, so `.gitignore` excludes `*.pth` and `*.pt`.

| Checkpoint | Size | What it is |
|---|---|---|
| `best_model.pth` | 84 MB | copy-move model, the checkpoint `inference.py` loads by default |
| `model.pth` | 84 MB | copy-move model, saved at the end of the run |
| `best_efficientnet_b4.pth` | 223 MB | splicing classifier, best epoch (15) |
| `efficientnet_b4_full.pth` | 75 MB | splicing classifier, full model |
| `efficientnet_b4_scripted.pt` | 76 MB | TorchScript export of the splicing classifier |

They are kept in the project's Google Drive folder rather than here; ask a team member for access. Download a checkpoint next to your working directory, or point `--weights` at it.

## Team

Benha University, Faculty of Computers and Artificial Intelligence, Department of Cybersecurity and Digital Forensics, 2026.

| Member | Contribution |
|---|---|
| Ibrahim Emam | Desktop application (Tkinter) and the classical computer-vision analysis layer (OpenCV: SIFT, GLCM, DCT, wavelet transforms). The application source is not in this repository. |
| Yassmeen Wael | Copy-move localization model: UNet++ / EfficientNet-B4, training, evaluation and the qualitative result grids. |
| Beshoy Reda | Splicing detection model: EfficientNet-B4 classifier, training and evaluation. |

## License

No license file is included. The code and results are published for viewing and reference as a university graduation project, not under an open-source license. Please contact the authors before reusing the code or the trained weights in other work.
