################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

# DONT USE THIS. USE HAND.PY - IT HAS THE REPEATABLE FUNCTIONS #

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

################################################################

import os, urllib.request
import cv2, numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", MODEL_PATH)

_detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH), num_hands=1))

def detect(bgr):
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return _detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

def get_landmarks(bgr):
    """21 landmarks, or None if no hand found."""
    r = detect(bgr)
    return r.hand_landmarks[0] if r.hand_landmarks else None

_hands = mp.tasks.vision.HandLandmarksConnections
_draw = mp.tasks.vision.drawing_utils
_styles = mp.tasks.vision.drawing_styles

def draw_landmarks(bgr):
    """Returns (RGB image with landmarks drawn, whether a hand was found)."""
    out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    r = detect(bgr)
    for lms in r.hand_landmarks:
        _draw.draw_landmarks(out, lms, _hands.HAND_CONNECTIONS,
                             _styles.get_default_hand_landmarks_style(),
                             _styles.get_default_hand_connections_style())
    return out, bool(r.hand_landmarks)

if __name__ == "__main__":      # only runs when you press Run on this file
    img = cv2.imread(os.path.join(HERE, "image.jpg"))
    vis, found = draw_landmarks(img)
    print("Hand found" if found else "No hand found")