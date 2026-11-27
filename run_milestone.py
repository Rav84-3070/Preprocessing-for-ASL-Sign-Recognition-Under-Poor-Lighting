import pathlib
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import ConfusionMatrixDisplay


from hand import get_landmarks, draw_landmarks               # MediaPipe wrapper
from kNN import landmarks_to_features, knn                   # kNN classifier
from kNN import param_grid

TRAIN_DIR = pathlib.Path('Data/train')
TEST_DIR = pathlib.Path('Data/test')


# ----- DEGRADATION -----

def darken(bgr, gamma=2.5):
    return (255 * (bgr / 255.0) ** gamma).astype(np.uint8)


# ----- LOADING -----

def get_label(path):
    """Letter from the Pascal VOC XML next to the image (falls back to filename)."""
    xml = path.with_suffix('.xml')
    if xml.exists():
        return ET.parse(xml).getroot().find('object/name').text
    return path.name[0].upper()

def load(folder):
    """List of (BGR image, label) for every jpg in the folder."""
    return [(cv2.imread(str(p)), get_label(p)) for p in sorted(folder.glob('*.jpg'))]


# ----- EVALUATION -----

def evaluate(test, transform):
    """Detection rate and accuracy after applying `transform` to every test image.
    An image where no hand is found counts as incorrect."""
    found = correct = 0
    for img, label in test:
        proc = transform(img)
        lms = get_landmarks(proc)
        if lms is None:
            continue
        found += 1
        if knn.predict([landmarks_to_features(lms, proc.shape)])[0] == label:
            correct += 1
    n = len(test)
    return found / n, correct / n


if __name__ == "__main__":
    # Train on clean, well-lit images only (functions from Ryan's file)
    X, y = [], []
    for img, label in load(TRAIN_DIR):
        lms = get_landmarks(img)
        if lms is not None:
            X.append(landmarks_to_features(lms, img.shape))
            y.append(label)
    print(f"Trained on {len(X)} images, classes: {sorted(set(y))}")

    # This line caches the features, since mediapipe take a long time, this is handy for
        # retraining a classifier w/out the slow portion of mediapipe
        # note - this saves as features, not landmarks
        # saves to .npz file, which you can load with : 
            # data = np.load("train_feats.npz")
            # X, y = data["X"], data["y"] 
    np.savez("train_feats.npz", X=np.array(X), y=np.array(y))

    knn.fit(np.array(X), y)
    
    grid = GridSearchCV(
    knn,
    param_grid,
    cv=StratifiedKFold(5, shuffle=True, random_state=0),
    scoring="accuracy",
    n_jobs=-1,
)
    grid.fit(X, y)

    # Test: original vs darkened and track hand detection and accuracy
    test = load(TEST_DIR)
    for name, fn in [("original", lambda im: im), ("darkened", darken)]:
        det, acc = evaluate(test, fn)
        print(f"{name:9s} detection rate: {det:.0%}   accuracy: {acc:.0%}   ({len(test)} images)")

    #printing a confusion matrix to show where classifier gets confused
    pred = cross_val_predict(knn, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    ConfusionMatrixDisplay.from_predictions(y, pred, xticks_rotation=90)

    print(grid.best_params_)
    print(grid.best_score_)

    res = pd.DataFrame(grid.cv_results_)
    cols = ["param_kneighborsclassifier__n_neighbors",
            "param_kneighborsclassifier__weights",
            "param_kneighborsclassifier__metric",
            "mean_test_score", "std_test_score", "rank_test_score"]

    top = res[cols].sort_values("rank_test_score").head(10)
    top.columns = ["k", "weights", "metric", "mean_acc", "std", "rank"]
    print(top.to_string(index=False))

    # Figure: first test image, original vs darkened, with MediaPipe landmarks
    original = test[0][0]
    dark = darken(original)

    orig_vis, orig_found = draw_landmarks(original)
    dark_vis, dark_found = draw_landmarks(dark)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 6))
    ax1.imshow(orig_vis)
    ax1.set_title("Original" + ("" if orig_found else " (no hand found)"))
    ax1.axis("off")
    ax2.imshow(dark_vis)
    ax2.set_title("Darkened (gamma = 2.5)" + ("" if dark_found else " (no hand found)"))
    ax2.axis("off")
    plt.tight_layout()
    plt.savefig("dark_vs_normal.png", dpi=200)
    plt.show()