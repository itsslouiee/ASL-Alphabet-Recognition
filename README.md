# ASL Fingerspelling Recognizer

Real-time recognition of 24 static ASL letters (A-Y, without J and Z) plus a `NO_SIGN` class,
using MediaPipe hand cropping and a fine-tuned MobileNetV2.

![demo](docs/demo.gif)  <!-- TODO: short webcam GIF -->

## Highlights
- 95.9% test accuracy on unseen signers (TODO: confirm which test set, see note below)
- Trained on 4 sources, with splits made by signer, never by random image
- Live webcam demo with 1-second voting for stable predictions
- Adversarial robustness study (FGSM) on the trained model

## Results
![Results summary](docs/evaluation/results_summary.png)
![Confusion matrix](docs/evaluation/confusion_matrix.png)
![Training curves](docs/evaluation/training_curves.png)

| Test set | Images | Accuracy |
|---|---|---|
| Unseen signers (P7) | 2,400 | 97.4% |
| Unseen signers (P15) | 1,198 | 93.7% |
| Unseen conditions, NO_SIGN (P13-test) | 43 | 74.4% |
| **Overall** | 3,641 | **95.9%** |

Weakest classes: P (73% recall), NO_SIGN (74%). Most confused pairs: TODO.

## Project structure
```
src/
  camera.py        webcam helpers
  capture.py       record your own photos
  hand_crop.py     MediaPipe hand detection + square crop
  data_loader.py   dataset and dataloaders
  model.py         MobileNetV2 + freeze/unfreeze helpers
  train.py         two-stage training
  evaluate.py      test metrics + figures
  report.py        figure generation
  webcam.py        live demo
data/              train / val / test, one folder per class
models/            checkpoints + hand_landmarker.task
docs/evaluation/   result figures
dataset_log.md     dataset sources, splits, naming
```

## Installation
TODO: python version, `pip install -r requirements.txt`, GPU note

## Usage
1. **Prepare the data**: see [dataset_log.md](dataset_log.md)
2. **Train**: `python src/train.py`
3. **Evaluate**: `python src/evaluate.py`
4. **Live demo**: `python src/webcam.py` (press `q` to quit)
5. **Record your own data**: `python src/capture.py --setup grey_bright`

## Dataset
Short summary table (source, signers, split) and a link to `dataset_log.md` for the details.
Include 1 sample image per source if you like.

## Method
- **Preprocessing**: MediaPipe landmarks, then a square crop with 25% margin, resized to 224x224. The same function is used for training and the live demo.
- **Model**: MobileNetV2 pretrained on ImageNet
- **Training**: Stage 1 head only (3 epochs, lr 1e-3), Stage 2 last 6 blocks (7 epochs, lr 1e-4), AdamW, label smoothing 0.1
- **Live inference**: per-frame prediction, then a majority vote over 1 s (60% agreement)

## Adversarial robustness
![FGSM example](docs/evaluation/fgsm_example.png)
Describe the attack (FGSM, eps = X/255), the success rate, and what it means.
TODO: add the success rate, and targeted attacks if you ran them.

## Limitations
- J and Z are excluded because they need motion
- M/N/S/T are visually similar (hard cases)
- Little data in new environments (NO_SIGN drops to 74% in a new location)
- Single-frame model, no temporal context

## Future work
TODO

## Credits & citations
Kaggle ASL Alphabet, Mendeley ASL-HG, SignAlphaSet (full citations in `dataset_log.md`), MediaPipe, PyTorch.

## Data availability
The dataset is not included in this repository:
- **Public sources** (Kaggle ASL Alphabet, Mendeley ASL-HG, SignAlphaSet) have their own
  licenses. Download them from the links in [dataset_log.md](dataset_log.md).
- **My own webcam recordings** (P13) are private and not released.

The trained model in `models/` can be used as is with `python src/webcam.py`.
To retrain on your own data, follow the folder layout and naming convention in
`dataset_log.md` and record photos with `python src/capture.py --setup <name>`.

## 📊 Results

| Test Set | Accuracy | Description |
| :--- | :--- | :--- |
| **Validation** | **91.24%** | Mendeley Volunteers P9 & P10 (Unseen signers) |
| **Test** | **88.58%** | Mendeley Volunteers P6 & P7 (Completely unseen holdout set) |

*Note: The validation and test sets contain completely different volunteers than the training set, ensuring an honest evaluation of the model's ability to generalize to new people.*

### Model Architecture & Preprocessing
* **Backbone:** Pretrained **MobileNetV2** adapted for 25-class ASL hand sign classification.
* **Two-Stage Fine-Tuning:** First trained only the custom classification head with a frozen backbone, then unfroze the final 6 feature blocks for end-to-end fine-tuning.
* **Image Normalization:** Because the backbone uses ImageNet weights, all inputs (training, webcam inference, and adversarial evaluation) are scaled to `[0.0, 1.0]` RGB tensors and standardized using the fixed ImageNet channel constants:
  * **Mean:** `[0.485, 0.456, 0.406]`
  * **Std:** `[0.229, 0.224, 0.225]`
