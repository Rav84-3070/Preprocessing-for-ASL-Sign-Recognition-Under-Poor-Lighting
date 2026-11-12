#@markdown We implemented some functions to visualize the hand landmark detection results. <br/> Run the following cell to activate the functions.
import urllib.request
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

###################################
##### VISUALIZATION UTILITIES #####
###################################

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles 

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54) # vibrant green

def draw_landmarks_on_image(rgb_image, detection_result):
  hand_landmarks_list = detection_result.hand_landmarks
  handedness_list = detection_result.handedness
  annotated_image = np.copy(rgb_image)

  # Loop through the detected hands to visualize.
  for idx in range(len(hand_landmarks_list)):
    hand_landmarks = hand_landmarks_list[idx]
    handedness = handedness_list[idx]

    # Draw the hand landmarks.
    mp_drawing.draw_landmarks(
      annotated_image,
      hand_landmarks,
      mp_hands.HAND_CONNECTIONS,
      mp_drawing_styles.get_default_hand_landmarks_style(),
      mp_drawing_styles.get_default_hand_connections_style())

    # Get the top left corner of the detected hand's bounding box.
    height, width, _ = annotated_image.shape
    x_coordinates = [landmark.x for landmark in hand_landmarks]
    y_coordinates = [landmark.y for landmark in hand_landmarks]
    text_x = int(min(x_coordinates) * width)
    text_y = int(min(y_coordinates) * height) - MARGIN

    # Draw handedness (left or right hand) on the image.
    cv2.putText(annotated_image, f"{handedness[0].category_name}",
                (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, HANDEDNESS_TEXT_COLOR, FONT_THICKNESS, cv2.LINE_AA)

  return annotated_image

###############################
##### DOWNLOAD TEST IMAGE #####
###############################

import os 

script_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(script_dir, "image.jpg")
model_path = os.path.join(script_dir, "hand_landmarker.task")

# Download the model once, if it's missing
if not os.path.exists(model_path):
    print("Downloading hand landmarker model...")
    model_url = ("https://storage.googleapis.com/mediapipe-models/"
                 "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
    urllib.request.urlretrieve(model_url, model_path)

# Use an existing image.jpg
if not os.path.exists(image_path):
    raise SystemExit("Put a photo with a visible hand in this folder and name it image.jpg")

#######################################
##### RUN INFERENCE AND VISUALIZE #####
#######################################

# STEP 1: Import the necessary modules.

# STEP 2: Create an HandLandmarker object.
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options,
                                       num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

# STEP 3: Load the input image.
image = mp.Image.create_from_file(image_path)

# STEP 4: Detect hand landmarks from the input image.
detection_result = detector.detect(image)

# STEP 5: Process the classification result. In this case, visualize it.
if detection_result.hand_landmarks:
    print("Hands found! Building local window visualization...")
    annotated_image = draw_landmarks_on_image(image.numpy_view(), detection_result)
    
    # Corrected display wrapper with mandatory window title parameter
    cv2.imshow("MediaPipe Landmarks Output Window", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
    
    print("Click on the image window and press any key to safely exit.")
    cv2.waitKey(0) # Forces window layer execution to halt so it stays open
    cv2.destroyAllWindows()
else:
    print("Inference completed, but no hands were recognized in the sample image context.")