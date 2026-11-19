# Dataset Log

This document tracks the datasets used in the project, their citations, and how their images are assigned to the training, validation, and test sets.

The project focuses on 24 ASL alphabet letters and a `NO_SIGN` class, making a total of 25 classes. Numbers, as well as the letters J and Z, are excluded since they require movement to be properly recognized.

The goal is to develop a model that generalizes across different signers, backgrounds, and recording conditions, rather than relying only on one person's hand and background. To increase diversity, multiple datasets are combined with custom webcam recordings.


## 1. Kaggle ASL Alphabet (grassknoted)

- **Date Added:** 2026-11-01
- **Link:** [Kaggle - grassknoted/asl-alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- **Citation:** Akash Nagaraj (2018). *ASL Alphabet*. Kaggle. DOI: [10.34740/KAGGLE/DSV/29550](https://doi.org/10.34740/kaggle/dsv/29550)
- **Participant ID:** P11 (assigned ID).
- **Assignment:** Training only.
- **Raw structure:** 3,000 images per letter (`A1.jpg` ... `A3000.jpg`). Background and lighting change roughly every 1,000 images, so each letter looks like 3 recording sessions of 1,000 images.
- **Size Used:** 100 images per letter for 22 letters (M and N excluded, see below), taken evenly spaced across the three blocks of 1,000 (34 + 33 + 33). Not the first N files, because that would only cover one session.
- **`NO_SIGN`:** 100 images from the `nothing` folder.
- **Excluded letters:** M and N. This signer's M and N differ from the standard sign shown in the other datasets, so they would give the model contradictory examples. Replaced by extra SignAlphaSet images (see section 3).

## 2. Mendeley ASL-HG (Raw)

- **Date Added:** 2026-11-03
- **Link:** [Mendeley Data - ASL-HG](https://data.mendeley.com/datasets/j4y5w2c8w9/1)
- **Data article:** [Data in Brief](https://www.sciencedirect.com/science/article/pii/S2352340926000454) (provides further details about the dataset collection and preprocessing methodology).
- **Citation:** Pranto, Md. Famidul Islam ; Islam, Md. Rifatul; Akbor, Md. Ali; Ghosh, Nabonita; Alam, Md. Rahatun; Chaki, Sudipto; Islam, Md Masudul (2025), “ASL-HG: American Sign Language Hand Gesture Image Dataset”, Mendeley Data, V1, doi: 10.17632/j4y5w2c8w9.1
- **Participant IDs:** P1–P10.
- **Raw structure:** one folder per letter (26 folders), 1,000 images per letter, with filenames such as `P10_A_901.jpg`. Each participant contributed 100 images per letter.
- **Assignment:**
  - Training: P1–P5 and P8.
  - Validation(unseen signers): P9 and P10.
  - Test (unseen signers): P6 and P7.
- **Size Used:** all 100 images per letter per participant (24 classes).
  - Training: 600 per letter (6 participants).
  - Validation: 200 per letter (2 participants).
  - Test: 200 per letter (2 participants).

## 3. SignAlphaSet

- **Date Added:** 2026-11-05
- **Link:** [Mendeley Data - SignAlphaSet](https://data.mendeley.com/datasets/8fmvr9m98w/3)
- **Citation:** Garg, Bindu; Kasar, Manisha; Kashyap, Achyut; Vats, Amber; Sharma, Gunjan; Hange, Aditya (2025). "SignAlphaSet". Mendeley Data, V3. DOI: 10.17632/8fmvr9m98w.3
- **Participant ID:** P12 (assigned ID for a group of signers who are mixed together and not labelled. Seperating them cannot be done reliably).
- **Assignment:** Training only (since signers cannot be separated, it is never used for validation or test, to avoid data leakage).
- **Raw structure:** one folder per letter (26 folders), 1,000 images per letter, filenames such as `A_0.jpg`.
- **Size Used:** 100 images per letter (24 classes), random sample with a fixed seed. M and N have 200 each, to replace the excluded Kaggle M and N. Its signs are the clearest and most accurate of all the sources.

## 4. My Data (Custom Webcam Recordings)

- **Date Added:** 2026-11-10 to 2026-11-11
- **Link:** Private
- **Citation:** Hadji, Louisa (2026). *Custom ASL Webcam Recordings*.
- **Participant ID:** P13
- **Training sessions (P13):** `session01` 50 images per letter. Hand position and distance from the webcam are varied. Photos are full webcam frames, saved un-mirrored.
- **Extra `NO_SIGN` (training):** `session02` (41 images) and `session03` (19 images). Blurry images were removed by hand, that's why the counts are below 50.
- **`NO_SIGN` validation:** `session04` (50), recorded in a different spot from the training sessions and logged as `P13-val`.
- **`NO_SIGN` test:** `session05` (43), recorded in a different spot from the training and validations sessions and logged as `P13-test`.

## 5. Dataset Experiment: ASLYset (Excluded)

**Link:** [ASLYset dataset](https://data.mendeley.com/datasets/xs6mvhx6rh/1)
**Citation:** Rivera, Miguel (2019), “ASLYset”, Mendeley Data, V1, doi: 10.17632/xs6mvhx6rh.1

After the first evaluation revealed a large performance gap between the two test signers (P7: 98.8% vs P6: 78.4%), I experimented with adding ASLYset to the training data to increase dataset diversity.

The retrained model reported a higher overall test accuracy (95.9% vs 88.58%), but the two numbers are not comparable, because the test set was different in the two runs. On the images both runs share, the new model was not better: it was slightly worse on P7, and clearly worse on letter P and on `NO_SIGN`.

I decided to keep the first version. No images from this dataset are used in the final model.

**Lesson learned:** Never change the test set between two runs I want to compare. Compare on the same images, or re-run the old model on the new test set.

## Dataset Split Summary
The dataset contained **30,253 images** in total across 25 classes (24 ASL letters and NO_SIGN), before preprocessing and hand cropping.

**Training set**

| Dataset | Participant IDs | Images per letter |
|---|---|---:|
| Mendeley ASL-HG | P1–P5, P8 | 600 |
| Kaggle ASL Alphabet | P11 | 100 (0 for M and N) |
| SignAlphaSet | P12 | 100 (200 for M and N) |
| Custom webcam recordings | P13 | 50 |
| **Total** | | **850** |

**Validation set**

| Dataset | Participant IDs | Images per letter |
|---|---|---:|
| Mendeley ASL-HG | P9, P10 | 200 |

**Test set**

| Dataset | Participant IDs | Images per letter |
|---|---|---:|
| Mendeley ASL-HG | P6, P7 | 200 |

**Additional `NO_SIGN` images:**

| Split | Source | Number of images |
|---|---|---:|
| Training | Kaggle + Custom webcam | 160 |
| Validation | Custom webcam | 50 |
| Test | Custom webcam | 43 |

- **Validation** is used for decisions (learning rate, epochs, how many layers to fine-tune, augmentation).
- **Test** sets are used once, at the end, to report final results.

## Unified Dataset Preprocessing

The preprocessing pipeline consists of **two stages**. First, all selected images are combined into `dataset/`. Then, hand cropping is applied to produce the final processed dataset used for training and evaluation `data/`. The original raw datasets are never modified.

### Stage 1: Dataset Construction (`dataset/`)

All selected images are copied into `dataset/train`, `dataset/val`, `dataset/test`, one folder per class.

Images are renamed using a consistent naming convention:

`PARTICIPANT_CLASS_IMAGE_NUMBER`

- The image number **restarts at 1 for each participant and each class**. Example: `P1_A_1` to `P1_A_100`, `P8_A_1` to `P8_A_100`...
- The `NO_SIGN` class uses the same pattern, for example `P11_NO_SIGN_1`.
- A name never changes after the split.
- Participant IDs remain unique across the unified dataset and are used for organisation only.
- Every dataset-building script writes a `manifest` CSV with `new_name, original_path, dataset, split`, so any image can be traced back to its source.

### Stage 2: Hand Cropping (`dataset/` → `data/`)

`dataset/` is processed using a MediaPipe-based hand-cropping function. It detects the hand, extracts its bounding box with an additional margin, makes the crop square, and resizes it to the required input dimensions.

The processed images are saved in `data/`, preserving the original directory structure, class labels, and filenames. This is the final dataset used by `data_loader.py` for training, validation, and testing.

#### Processing rules:
- The **same crop function** is used for all datasets and later in the live webcam pipeline, so training crops match inference crops. This approach follows the hand detection and cropping methodology of the Mendeley ASL-HG authors.
- Augmentation is applied only to training data.
- Images where no hand is detected are excluded, except for `NO_SIGN` . Processing outcomes and hand detection statistics are recorded in `docs/crop_report.csv`.

## Notes
- **Dataset diversity:** The datasets contain images with different resolutions, backgrounds, hand appearances, and recording conditions. Combining them gives the model exposure to more varied examples.
- **No random image-level splits inside a source:** frames from the same signer or session are near-duplicates, so splitting them randomly between train and validation or test would leak information. Splits are always by participant or by recording session.