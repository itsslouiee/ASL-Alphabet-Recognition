# ASL Alphabet Recognizer

A computer vision project exploring real-time recognition of American Sign Language (ASL) alphabet gestures.

The system classifies **24 static letters and a `NO_SIGN` class** using webcam input. It focuses on static gestures, excluding numbers and the letters J and Z, which involve movement.

Built using **PyTorch, MobileNetV2, and MediaPipe**, the project combines multiple image datasets with custom webcam recordings to investigate model generalization across different signers and recording conditions.

The project also explores model performance through evaluation and adversarial attack experiments.

### Live Demo
![ASL Alphabet Recognition Demo](docs/demo.gif)

## Results

The model achieved **91.24% validation** and **88.58% test** accuracy.

| Evaluation | Participants | Accuracy |
|---|---|---:|
| Validation (unseen signers) | P9, P10 | 91.24% |
| Test (unseen signers) | P6, P7 | **88.58%** |

**Test participants:** P6 was a particularly challenging unseen signer due to the variation in hand angles. I deliberately kept this participant in the test set to assess how the model would perform under more challenging conditions, rather than limiting the evaluation to easier examples.

*Evaluation note: The validation and test sets contain completely different volunteers than the training set, ensuring an honest evaluation of the model's ability to generalize to new people.*



## Dataset

The project combines multiple ASL image datasets with custom webcam recordings to increase variation in signers, hand appearances, backgrounds, and recording conditions.

The dataset includes four sources:

- [ASL Alphabet (Kaggle)](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- [ASL-HG (Mendeley Data)](https://data.mendeley.com/datasets/j4y5w2c8w9/1)
- [SignAlphaSet (Mendeley Data)](https://data.mendeley.com/datasets/8fmvr9m98w/3)
- Custom webcam recordings

*Note: The dataset files are not included in this repository. Please download the original datasets from their respective sources.*

For a detailed breakdown of the datasets, participant assignments, data splits, preprocessing decisions, and dataset experiments, see the [dataset Log](docs/dataset_log.md).

## Model and Training

### Model Architecture

The project uses **MobileNetV2**, a lightweight convolutional neural network initialized with pretrained ImageNet weights. Its original classification layer is replaced with a custom 25-class classifier for the ASL alphabet and `NO_SIGN`.

The model contains approximately **2.26 million parameters**.

### Training Strategy

Training uses a two-stage transfer-learning approach:

1. **Classifier training:** The pretrained backbone is frozen while the new classification head is trained for 3 epochs.
2. **Fine-tuning:** The last 6 backbone blocks are unfrozen and trained alongside the classifier for another 7 epochs, allowing the model to adapt its learned features to ASL gestures.

The training configuration includes:

- **Optimizer:** AdamW
- **Learning rate:** 0.001 for classifier training, then 0.0001 for fine-tuning
- **Loss function:** Cross-Entropy with label smoothing (0.1)
- **Weight decay:** 0.0001
- **Learning rate scheduler:** Cosine Annealing
- **Batch size:** 64
- **Input size:** 224 × 224 pixels

### Data Augmentation

To introduce variation during training, brightness and contrast are randomly adjusted using ColorJitter. Validation and test images are not augmented.

All input images are resized to 224 × 224 pixels, converted to RGB tensors, and normalized using ImageNet mean and standard deviation to match the pretrained backbone's expected input format.

The model checkpoint with the highest validation accuracy is saved in [`models`](models/) and used for final evaluation.

### Live Inference

The webcam application processes each frame independently:

1. Detects the hand using MediaPipe.
2. Extracts and resizes the hand region to 224 × 224.
3. Passes the cropped image to MobileNetV2 for classification.
4. Displays the frame-level prediction and confidence.

To reduce fluctuations between consecutive predictions, a **sliding-window majority vote** is applied over the previous 1 second of predictions. A result is displayed only when the most frequent class accounts for at least **60% of the predictions** in that window.

![Live Inference Pipeline](docs/inference-pipeline.svg)

## Evaluation Details

Detailed evaluation results, including the confusion matrix, training curves, and performance summaries, are available in [`docs/evaluation/`](docs/evaluation/).

## Adversarial Testing

To investigate the model's robustness, I conducted white-box adversarial experiments using **FGSM** and **PGD**, testing both targeted and untargeted attacks. Using correctly classified test images from an unseen signer, I examined how small pixel-level perturbations could change the model's predictions and confidence, and how different perturbation strengths affected the attacks.

The implementation, visualizations, and detailed findings are available in [`adversarial_attacks.ipynb`](adversarial_attacks.ipynb).


## Project Structure

```text
├── src/
│   ├── model.py           # MobileNetV2 model definition
│   ├── data_loader.py     # Dataset loading and transformations
│   ├── train.py           # Two-stage transfer learning
│   ├── evaluate.py        # Model evaluation
│   ├── hand_crop.py       # MediaPipe hand detection and cropping
│   ├── capture.py         # Collect custom webcam images
│   └── webcam.py          # Real-time ASL recognition
│
├── scripts/
│   ├── build_dataset.py   # Combine selected dataset sources
│   └── crop_dataset.py    # Preprocess images using hand detection
│
├── data/                  # Processed training, validation, and test sets
├── models/                # Trained checkpoints and MediaPipe task file
│
├── docs/
│   ├── dataset_log.md     # Dataset sources, splits, and decisions
│   ├── crop_report.csv    # Preprocessing results
│   ├── manifests/         # Dataset manifests
│   └── evaluation/        # Evaluation figures and results
│
├── adversarial_attacks.ipynb  # FGSM and PGD experiments
├── requirements.txt
└── README.md
```
*Only the main project files and directories are shown*

## Installation and Usage

The repository includes a pretrained model checkpoint (`.pth`) and the MediaPipe hand landmarker task file, allowing you to run the webcam demo directly without training the model.

#### 1. Clone the repository

```bash
git clone https://github.com/itsslouiee/ASL-Alphabet-Recognition.git
cd ASL-Alphabet-Recognition
```

#### 2. Install dependencies

```bash
pip install -r requirements.txt
```

#### 3. Run the webcam demo

```bash
python src/webcam.py
```

#### 4. Train the model (Optional)

To train the model using your own images:

1. Use `src/capture.py` to collect webcam images of your ASL gestures:

   ```bash
   python src/capture.py --setup <name>
   ```
2. Prepare and organize the dataset following the [Dataset Log](docs/dataset_log.md).
3. Run the training code locally or in Google Colab with a GPU runtime.

Make sure to upload the prepared `data/` directory, `requirements.txt`, and these three files from `src/`:

- `train.py` for the training process.
- `model.py` for the MobileNetV2 architecture.
- `data_loader.py` for loading and preprocessing the dataset.

**For evaluation**, also upload:

- `evaluate.py` to calculate performance metrics.
- `report.py` to generate evaluation figures.


## Limitations and Future Improvements

The current system has some areas that could be further explored:

- **Static gestures only:** J and Z are excluded because they require movement. Extending the system to dynamic gestures would be a natural next step.
- **Visually similar gestures:** Some letters, particularly M, N, S, T, and A, are similar and can be difficult to distinguish them.
- **Signer variation:** Performance differs between unseen signers, highlighting the importance of testing across different signing styles and hand appearances.
- **Dataset diversity and hand angles:** Adding more signers, backgrounds, recording conditions, and hand orientations to the training and test sets would help improve generalization and provide a broader evaluation.

## License

The code in this repository is released under the [MIT License](LICENSE).
