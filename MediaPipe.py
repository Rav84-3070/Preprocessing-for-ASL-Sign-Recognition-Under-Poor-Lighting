import os
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def get_42_normalized_features(hand_landmarks):
    # Extract the 21 (x, y) coordinates
    coords = [[lm.x, lm.y] for lm in hand_landmarks]

    # Convert to wrist-relative coordinates (landmark 0 is the wrist)
    wrist_x, wrist_y = coords[0][0], coords[0][1]
    relative_coords = [[x - wrist_x, y - wrist_y] for x, y in coords]

    # Flatten into a single list of 42 numbers
    flattened = [val for pair in relative_coords for val in pair]

    # Normalize values to [-1, 1] range
    max_val = max(map(abs, flattened))
    if max_val != 0:
        flattened = [val / max_val for val in flattened]

    return flattened

# Set up file paths
script_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_dir, "image.jpg")
model_path = os.path.join(script_dir, "hand_landmarker.task")

# Download the model once if missing
if not os.path.exists(model_path):
    print("Downloading hand landmarker model...")
    model_url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    urllib.request.urlretrieve(model_url, model_path)

if not os.path.exists(image_path):
    raise SystemExit("Put a photo with a visible hand in this folder and name it image.jpg")

# Initialize HandLandmarker (set num_hands=1 for single-symbol classification)
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

# Load image and detect landmarks
image = mp.Image.create_from_file(image_path)
detection_result = detector.detect(image)

# Extract and output the 42 numbers
if detection_result.hand_landmarks:
    hand_landmarks = detection_result.hand_landmarks[0]
    features_42 = get_42_normalized_features(hand_landmarks)
    
    print(f"Total numbers: {len(features_42)}")
    print(features_42)
else:
    print("No hands detected in image.jpg.")
