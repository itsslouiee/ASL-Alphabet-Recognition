# Dataset Log

This document tracks the datasets used in the project, their citations, and how their images are assigned to the training, validation and test sets.

For this project, I will focus on 24 ASL alphabet letters and a `NO_SIGN` class. I will exclude numbers, as well as the letters J and Z, since they require movement to be properly recognized.

I want this model to work with different people and backgrounds, not just with my own hand and background. That's why I decided to combine multiple datasets and add my own images to increase diversity.


## 1. Kaggle ASL Alphabet (grassknoted)

- **Date Added:** 2026-11-01
- **Link:** [Kaggle - grassknoted/asl-alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- **Citation:** Akash Nagaraj (2018). *ASL Alphabet*. Kaggle. DOI: 10.34740/KAGGLE/DSV/29550
- **Participant ID:** P11 (assigned ID).
- **Assignment:** Training only.
- **Raw structure:** 3,000 images per letter (`A1.jpg` ... `A3000.jpg`). Background and lighting change roughly every 1,000 images, so each letter looks like 3 recording sessions of 1,000 images.
- **Size Used:** 100 images per letter for 22 letters (M and N excluded, see below), taken evenly spaced across the three blocks of 1,000 (34 + 33 + 33). Not the first N files, because that would only cover one session.
- **`NO_SIGN`:** 100 images from the `nothing` folder.
- **Excluded letters:** M and N. This signer's M and N differ from the standard sign shown in the other datasets, so they would give the model contradictory examples. Replaced by extra SignAlphaSet images (see section 3).

## 2. Mendeley ASL-HG (Raw)

- **Date Added:** 2026-11-03
- **Link:** [Mendeley Data - ASL-HG](https://data.mendeley.com/datasets/48dg9vhmyk/2)
- **Data article:** [Data in Brief](https://www.sciencedirect.com/science/article/pii/S2352340926000454) (provides further details about the dataset collection and preprocessing methodology).
- **Citation:** Ahmed Sowrow, Ab. Rahim; Iftekhar, Md Iftekhar Alam Sarker; Prova, Sadia Islam; Huq, Mohammad Rezwanul (2024). "Images of American Sign Language (ASL) Alphabet Gestures". Mendeley Data, V2. DOI: 10.17632/48dg9vhmyk.2
- **Participant IDs:** P1–P10.
- **Raw structure:** one folder per letter (26 folders), 1,000 images per letter, with filenames such as `P10_A_901.jpg`. Each participant contributed 100 images per letter.
- **Assignment:**
  - Training: P1–P5 and P8.
  - Validation: P9 and P10.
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
- **Size Used:** 100 images per letter (24 classes), random sample with a fixed seed (42). M and N have 200 each, to replace the excluded Kaggle M and N. Its signs are the clearest and most accurate of all the sources.

## 4. My Data (Custom Webcam Recordings)

- **Date Added:** Currently being collected using `capture.py`.
- **Link:** Private
- **Citation:** Hadji, Louisa (2026). *Custom ASL Webcam Recordings*.
- **Participant ID:** P13 (same signer across all recording conditions).
- **Training session(s):** 200 images per class (24 letters + `NO_SIGN`), with 50 images per class for each of 4 conditions (bright-light and low-light conditions). Hand position and distance from the webcam are varied.
- **Holdout session (test only):** a fifth session recorded in a different room, lighting and distance from the four training conditions. 25–50 images per letter, plus `NO_SIGN`. Recorded separately (`capture.py --setup holdout`) and **never used for training or tuning**. Logged as `P13-holdout` to make clear it measures *unseen conditions with a seen signer*, not unseen signers.


## Split Plan (per letter, 24 letters)

| Split | Source | Participant IDs | Per letter |
|---|---|---|---|
| **Train** | Mendeley ASL-HG | P1–P5, P8 | 600 |
| | Kaggle | P11 | 100 (0 for M and N) |
| | SignAlphaSet | P12 | 100 (200 for M and N) |
| | My webcam | P13 | 200 |
| | | **Train total** | **1,000** |
| **Validation** | Mendeley ASL-HG | P9, P10 | **200** |
| **Test: unseen signers** | Mendeley ASL-HG | P6, P7 | **200** |
| **Test: unseen conditions** | My webcam holdout | P13-holdout | **25–50** |

- **Validation** is used for decisions (learning rate, epochs, how many layers to fine-tune, augmentation). It may be used repeatedly.
- **Test** sets are used once, at the end, to report final results. Results are reported separately per test set (and per signer for P6 and P7), never only as one combined number.
- After the settings are final, the model may be retrained on train + validation together.

### `NO_SIGN`

- **Train:** 100 from Kaggle (`nothing`) + 200 of my own.
- **Validation / test:** to be recorded by me in a spot or room not used for training (about 50 for validation; the holdout session also includes `NO_SIGN`).

---

## Unified Dataset

All selected datasets are combined into one unified dataset (`dataset/train`, `dataset/val`, `dataset/test`, one folder per class) and loaded in `data_loader.py`. Original raw datasets are never modified.

### Naming Convention

`PARTICIPANT_CLASS_IMAGE_NUMBER`

- The image number **restarts at 1 for each participant and each class**. Example: `P1_A_1` to `P1_A_100`, `P8_A_1` to `P8_A_100`, `P11_A_1` to `P11_A_100`, `P13_A_1` to `P13_A_200`.
- The combination of participant, class and number is unique, so no global number blocks are reserved.
- The `NO_SIGN` class uses the same pattern, for example `P11_NO_SIGN_1`.
- A name never changes after the split.
- Participant IDs remain unique across the unified dataset. For datasets without verified signer identities (P11, P12), the IDs are used for organisation only and should not be read as confirmed individual signers.
- Every dataset-building script writes a `manifest` CSV with `new_name, original_path, dataset, split`, so any image can be traced back to its source.
- Sampling is reproducible: fixed seed (42) for random sampling, evenly spaced selection for Kaggle.


## Preprocessing Plan

Preprocessing is done in two stages, so the sampling and the cropping can be changed independently:

1. **Stage 1: select, rename and split.** Raw images are copied into `dataset/train|val|test/<CLASS>/` using the naming convention above. No resizing or cropping.
2. **Stage 2: hand crop.** A single MediaPipe-based crop function (hand box + margin, made square) is run on every image and written to a separate folder, keeping the same structure and filenames.

Rules:
- The **same crop function** is used for all datasets and later in the live webcam pipeline, so training crops match inference crops. This follows the approach of the Mendeley ASL-HG authors (MediaPipe hand detection and cropping to remove irrelevant background), but applied consistently to every source.
- Images where MediaPipe finds no hand are dropped from training and counted. For test sets, the detection rate is reported separately.
- Augmentation is applied only to training data.


## Open Decisions

- Final definition of `NO_SIGN`: "no hand present" (can be handled by MediaPipe finding no hand) versus "hand present but not signing a letter" (resting hand, transitions). This affects what to record and whether Kaggle's `nothing` folder is suitable. A separate `UNKNOWN` class is still being considered.
- Crop margin around the hand (try about 20–30% and check visually).


## Notes

- **Dataset diversity:** The datasets contain images with different resolutions, backgrounds, hand appearances, and recording conditions. Combining them gives the model exposure to more varied examples.
- **No random image-level splits inside a source:** frames from the same signer or session are near-duplicates, so splitting them randomly between train and validation or test would leak information. Splits are always by participant or by recording session.