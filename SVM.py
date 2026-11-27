# SVM.py
'''
SVM was found to be the best classifier for this objective,
with the highest overall accuracy and highest accuracy given a hand was detected through mediapipe
'''

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from run_milestone import load, darken, TEST_DIR
from hand import get_landmarks
from kNN import landmarks_to_features

# Best hyperparameters from the grid search 
BEST_PARAMS = {"C": 100, "gamma": 0.001, "kernel": "rbf"}

def build_model():
    return make_pipeline(StandardScaler(), SVC(**BEST_PARAMS))

def train(path="train_feats.npz"):
    data = np.load(path)
    model = build_model()
    model.fit(data["X"], data["y"])
    return model

def evaluate(model, test, transform):
    """Returns detection rate, accuracy given detection, overall accuracy."""
    found = correct = 0
    for img, label in test:
        proc = transform(img)
        lms = get_landmarks(proc)
        if lms is None:
            continue
        found += 1
        if model.predict([landmarks_to_features(lms, proc.shape)])[0] == label:
            correct += 1
    n = len(test)
    return {"detection": found / n,
            "acc_given_detected": correct / found if found else 0.0,
            "overall_acc": correct / n}

if __name__ == "__main__":
    best_model = train()
    joblib.dump(best_model, "svm_model.joblib")   # reload later with joblib.load

    test = load(TEST_DIR)
    conditions = {"lit": lambda im: im, "dark": darken}
    rows = [{"condition": c, **evaluate(best_model, test, f)}
            for c, f in conditions.items()]
    print(pd.DataFrame(rows).round(3).to_string(index=False))