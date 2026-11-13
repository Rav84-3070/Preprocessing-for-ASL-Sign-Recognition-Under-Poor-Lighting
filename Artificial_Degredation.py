import numpy as np
from PIL import Image
import pathlib

TEST_DIR = pathlib.Path('Data/test')

# ----- LOAD IMAGES -----

# Get images paths
paths = sorted(TEST_DIR.glob('*.jpg'))

# Load images as numpy arrays
images = [np.array(Image.open(path).convert('RGB')) for path in paths]

import cv2

# Added darken function

def darken(bgr, gamma=2.5):
    return (255 * (bgr / 255.0) ** gamma).astype(np.uint8)














