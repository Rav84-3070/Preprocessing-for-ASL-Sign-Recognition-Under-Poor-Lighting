# Preprocessing for ASL Sign Recognition Under Poor Lighting

Code for the ECE 1390 final report, Team 1.
Repo: https://github.com/Rav84-3070/Preprocessing-for-ASL-Sign-Recognition-Under-Poor-Lighting

Python 3.11. The main run takes about 20 minutes.

## Setup

Run every command below from the project folder.

```
git clone https://github.com/Rav84-3070/Preprocessing-for-ASL-Sign-Recognition-Under-Poor-Lighting.git
cd Preprocessing-for-ASL-Sign-Recognition-Under-Poor-Lighting
python -m venv venv
```

Activate it. On Windows run `venv\Scripts\activate`. On Mac or Linux run `source venv/bin/activate`. Then:

```
pip install -r requirements.txt
```

## 1. Data

Download "American Sign Language Letters" (David Lee, Roboflow Universe, public domain):
https://universe.roboflow.com/david-lee-d0rhs/american-sign-language-letters

Choose Pascal VOC format with no augmentation (720 photos). Unzip it into these folders:

```
Data/train   (504 photos + xml)
Data/valid   (144)
Data/test    (72)
```

Then shorten the test label file names (A22_jpg.rf....xml becomes A22.xml). It is safe to run twice:

```
python Rename_Data.py
```

## 2. MediaPipe model

`hand_landmarker.task` is included in the repo, next to `hand.py`. If it is missing, download it from
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

## 3. Degraded test copies (Albumentations, seed 12)

```
python Artificial_Degredation.py
```

This makes `Data/test_degredation` (72 photos).

## 4. Training features

`train_feats.npz` (landmark features of the 504 training photos) is included in the repo, so there is nothing to run here.

## 5. Main result

```
python evaluate.py
```

Table 1 in the report is built from `results/svm/tables/final_summary.csv`.
Figure 2 is `results/svm/figures/final_comparison.png`.

## 6. Check the numbers in the report (optional)

```
python verify_report.py
```