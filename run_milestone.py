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

# placeholder gamma function
def darken(bgr, gamma=2.5):
    return (255 * (bgr / 255.0) ** gamma).astype(np.uint8)


# ----- LOADING -----

# just opens the .xml file and and finds what the label is (A, B, etc)
def get_label(path):
    """Letter from the Pascal VOC XML next to the image (falls back to filename)."""
    xml = path.with_suffix('.xml')  # find xml
    if xml.exists():
        return ET.parse(xml).getroot().find('object/name').text # find label
    return path.name[0].upper() # uppercase label

# makes a list of (image, letter)
def load(folder):
    """List of (BGR image, label) for every jpg in the folder."""
    return [(cv2.imread(str(p)), get_label(p)) for p in sorted(folder.glob('*.jpg'))]


# ----- EVALUATION -----

def evaluate(test, transform): # transform is the degradation function
    """Detection rate and accuracy after applying `transform` to every test image.
    An image where no hand is found counts as incorrect."""
    found = correct = 0
    
    # itterate over all images and labels
    for img, label in test:
        proc = transform(img)       # degradate image
        lms = get_landmarks(proc)   # run mediaPipe
        if lms is None:             # No hand found
            continue
        found += 1
        if knn.predict([landmarks_to_features(lms, proc.shape)])[0] == label:   # knn predicts
            correct += 1
    n = len(test)
    return found / n, correct / n


if __name__ == "__main__":
    # Train on clean, well-lit images only (function from Ryan's file)
    X, y = [], []
    
    # itterate over all train images and labels
    for img, label in load(TRAIN_DIR):
        lms = get_landmarks(img)
        if lms is not None: # if hand is found, keep track of hand and predicted label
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

    # Test original vs darkened and track hand detection and accuracy
    test = load(TEST_DIR)
    for name, fn in [("original", lambda im: im), ("darkened", darken)]:
        det, acc = evaluate(test, fn)
        print(f"{name:9s} detection rate: {det:.0%}   accuracy: {acc:.0%}   ({len(test)} images)")

    # Figure: first test image, original vs darkened, with MediaPipe landmarks
    original = test[0][0]
    dark = darken(original)

    orig_vis, orig_found = draw_landmarks(original)
    dark_vis, dark_found = draw_landmarks(dark)

    # plot for checkoff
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