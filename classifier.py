#classifier.py 
'''
Takes the features extracted from mediapipe using landmarks to features function
Allows us to not have to run mediapipe over and over again every time we want to train
and test a new classifier
'''

import numpy as np
import cv2
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import ConfusionMatrixDisplay

from run_milestone import load, darken ,TEST_DIR
from hand import get_landmarks
from kNN import landmarks_to_features


test = load(TEST_DIR)
data = np.load("train_feats.npz")
X, y = data["X"], data["y"] 

models = {
    "kNN (k=3, cosine)": make_pipeline(StandardScaler(),
        KNeighborsClassifier(3, weights="distance", metric="cosine")),
    "SVM rbf": make_pipeline(StandardScaler(), SVC(C=10)),
    "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "RandomForest": RandomForestClassifier(300, random_state=0),
    "MLP": make_pipeline(StandardScaler(),
        MLPClassifier((128, 64), alpha=1e-3, early_stopping=True,
                      max_iter=1000, random_state=0)),
    "LDA": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
}

cv = StratifiedKFold(5, shuffle=True, random_state=0)
for name, m in models.items():
    s = cross_val_score(m, X, y, cv=cv, n_jobs=-1)
    print(f"{name:20s} {s.mean():.3f} ± {s.std():.3f}")

searches = {
    "kNN": (
        make_pipeline(StandardScaler(), KNeighborsClassifier()),
        {
                "kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 11],
                "kneighborsclassifier__weights": ["uniform", "distance"],
                "kneighborsclassifier__metric": ["euclidean", "manhattan", "cosine"],
        }
    ),
    "SVM": (
        make_pipeline(StandardScaler(), SVC()),
        {
            "svc__C": [1, 10, 100, 1000],
            "svc__gamma": ["scale", 0.001, 0.01, 0.1],
            "svc__kernel": ["rbf"],
        },
    ),
    "MLP": (
        make_pipeline(StandardScaler(),
                      MLPClassifier(max_iter=1000, early_stopping=True, random_state=0)),
        {
            "mlpclassifier__hidden_layer_sizes": [(64,), (128,), (128, 64), (256, 128)],
            "mlpclassifier__alpha": [1e-4, 1e-3, 1e-2, 1e-1],
            "mlpclassifier__learning_rate_init": [1e-3, 1e-2],
        },
    ),
}

best = {}
for name, (pipe, grid_params) in searches.items():
    grid = GridSearchCV(pipe, grid_params, cv=cv, scoring="accuracy", n_jobs=-1)
    grid.fit(X, y)
    best[name] = grid
    print(f"{name}: {grid.best_score_:.3f}  {grid.best_params_}")

    res = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")
    print(res[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
          .head(8).to_string(index=False))

conditions = {
    "lit": lambda im: im,
    "dark": darken,
    # "dark+CLAHE": lambda im: clahe(darken(im)), "dark+Otsu": ...
}

for cname, transform in conditions.items():
    X, y = [], []
    for img, label in test:
        proc = transform(img)
        lms = get_landmarks(proc)
        if lms is not None:
            X.append(landmarks_to_features(lms, proc.shape))
            y.append(label)
    np.savez(f"test_{cname}.npz", X=np.array(X), y=np.array(y), n_total=len(test))
    print(f"{cname}: detected {len(X)}/{len(test)}")

# tuned models, already refit on all training data
final_models = {
    "kNN": best["kNN"].best_estimator_,
    "SVM": best["SVM"].best_estimator_,
    "MLP": best["MLP"].best_estimator_,
}

rows, preds = [], {}
for cname in ["lit", "dark"]:
    d = np.load(f"test_{cname}.npz")
    Xt, yt, n_total = d["X"], d["y"], int(d["n_total"])
    for mname, m in final_models.items():
        p = m.predict(Xt)
        preds[(mname, cname)] = (yt, p)
        n_correct = int((p == yt).sum())
        rows.append({
            "condition": cname, "model": mname,
            "detection": len(Xt) / n_total,
            "acc_given_detected": n_correct / len(Xt),
            "overall_acc": n_correct / n_total,
        })

print(pd.DataFrame(rows).round(3).to_string(index=False))

yt, p = preds[("SVM", "lit")]
ConfusionMatrixDisplay.from_predictions(yt, p, xticks_rotation=90)
