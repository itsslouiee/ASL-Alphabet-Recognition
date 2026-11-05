# Dataset Log

This document tracks the datasets used in the project, their citations, and how their images are assigned to the training and testing sets.

For this project, I will focus on 24 ASL alphabet letters and a `NO_SIGN` class. I will exclude numbers, as well as the letters J and Z, since they require movement to be properly recognized.

I want this model to work with different people and backgrounds, not just with my own hand and background. That's why I decided to combine multiple datasets and add my own images to increase diversity.

## 1. Kaggle ASL Alphabet (grassknoted)

- **Date Added:** 2026-11-01
- **Link:** [Kaggle - grassknoted/asl-alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- **Citation:** Akash Nagaraj (2018). *ASL Alphabet*. Kaggle. DOI: 10.34740/KAGGLE/DSV/29550
- **Participant ID:** P11 (assigned ID; actual signer identity not verified).
- **Assignment:** Training
- **Size Used:** 200 images per alphabet letter (24 classes) + 200 `NO_SIGN` images.

## 2. Mendeley ASL-HG (Raw)

- **Date Added:** 2026-11-03
- **Link:** [Mendeley Data - ASL-HG](https://data.mendeley.com/datasets/48dg9vhmyk/2)
- **Citation:** Ahmed Sowrow, Ab. Rahim; Iftekhar, Md Iftekhar Alam Sarker; Prova, Sadia Islam; Huq, Mohammad Rezwanul (2024). "Images of American Sign Language (ASL) Alphabet Gestures". Mendeley Data, V2. DOI: 10.17632/48dg9vhmyk.2
- **Participant IDs:** P1–P10.
- **Assignment:** Training: P1–P5 and P8–P10. Testing: P6–P7.
- **Size Used:** 100 images per letter per participant (24 classes).
  - Training: 800 images per letter (8 participants).
  - Testing: 200 images per letter (2 participants).

## 3. SignAlphaSet

- **Date Added:** 2026-11-05
- **Link:** [Mendeley Data - SignAlphaSet](https://data.mendeley.com/datasets/8fmvr9m98w/3)
- **Citation:** Garg, Bindu; Kasar, Manisha; Kashyap, Achyut; Vats, Amber; Sharma, Gunjan; Hange, Aditya (2025). "SignAlphaSet". Mendeley Data, V3. DOI: 10.17632/8fmvr9m98w.3
- **Participant ID:** P12 (assigned ID; actual signer identity not verified).
- **Assignment:** Training
- **Size Used:** 200 images per alphabet letter (24 classes).

## 4. My Data (Custom Webcam Recordings)

- **Date Added:** Currently being collected using `capture.py`.
- **Link:** Private
- **Citation:** Hadji, Louisa (2026). *Custom ASL Webcam Recordings*.
- **Participant ID:** P13 (same signer across all recording conditions).
- **Assignment:** Training
- **Size Used:** 200 images per class (24 letters + `NO_SIGN`), with 50 images per class for each of 4 lighting conditions.
- **Recording Conditions:** Three bright-light conditions and one low-light condition. I will also vary hand position and distance from the webcam.

---

## Unified Dataset

All selected datasets will eventually be combined into one unified dataset and loaded dynamically inside `data_loader.py`.

### Naming Convention

I will adopt a naming convention inspired by the Mendeley ASL-HG dataset:

`PARTICIPANT_CLASS_IMAGE_NUMBER`

The image numbering restarts for each letter and continues across participants. Each participant is assigned a block of 100 image numbers per letter.

Examples:

- P1_A: 1–100
- P2_A: 101–200
- P3_A: 201–300
- ...
- P11_A: 1001–1100
- P14_A: 1301–1400

Each dataset section specifies the participant IDs assigned to its images. Participant IDs will remain unique across the unified dataset. For datasets without verified signer identities, these IDs are used for dataset organisation and should not be interpreted as confirmed individual signer identities.

### Participant Summary

| Dataset | Participant IDs | Classes | Size Used | Assignment |
|---|---|---|---|---|
| Mendeley ASL-HG | P1–P5, P8–P10 | 24 letters | 100 per letter per signer (800 per letter total) | Training |
| Mendeley ASL-HG | P6–P7 | 24 letters | 100 per letter per signer (200 per letter total) | Testing |
| Kaggle ASL Alphabet | P11 | 24 letters + `NO_SIGN` | 200 per class | Training |
| SignAlphaSet | P12 | 24 letters | 200 per class | Training |
| My Data (Webcam) | P13 | 24 letters + `NO_SIGN` | 200 per class | Training |

### Notes

- **Train/test split:** P6 and P7 are reserved exclusively for testing to prevent data leakage and measure generalization to unseen signers. They are officially the 6–7 test duo.
- **Dataset diversity:** The datasets contain images with different resolutions, backgrounds, hand appearances, and recording conditions. Combining them gives the model exposure to more varied examples.
- **Sign Language MNIST:** I did not include this dataset because, although it is useful for learning and benchmarking classification, it does not automatically prepare a model for real-world webcam conditions. Additionally, the dataset is stored in CSV format (with pixel values flattened into rows) rather than as raw image files, which would require an extra preprocessing pipeline to convert back into spatial 2D images before feeding them into MobileNetV2.