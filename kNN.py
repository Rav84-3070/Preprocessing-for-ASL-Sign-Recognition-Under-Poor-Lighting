'''
ASL Image Processing Project
Team: Ryan McLister, Rafael Andres Valladares, Jack Robertson
Creation Date: 11/11/2026
'''

import numpy as np

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.spatial.distance import pdist
from sklearn.model_selection import GridSearchCV    #grid search for k1 through 11

# function to represent the landmarks in vectorized form to input to kNN classifier as features. 
# function take the 21 landmarks mediapipe produces, translates the wrist as origin
    # scales so the handsize doesn't impact classification, and flattens to vector

'''Parameters: 21 landmark points from mediapipe, image shape to scale height and width (must be unprocessed image shape, no crop)
        boolean if we want to incoroporate z axis (depth)'''
# Returns landmarks as vector 
def landmarks_to_features(hand_landmarks, img_shape, use_z = True):

    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])

    pts[:, 0] *= img_shape[1]      # x, pixels (width)
    pts[:, 1] *= img_shape[0]      # y,  pixels (height)
    pts[:, 2] *= img_shape[1]      # z uses the same scale as x

    # palm size: wrist (0) to middle-finger knuckle (9); pdist handles translation and rotation
    scale = np.linalg.norm(pts[9, :2] - pts[0, :2])
    pts /= (scale + 1e-8)

    if not use_z:
        pts = pts[:, :2]

    return pdist(pts)              # 210 pairwise distances


#Media pipe takes images, does drawing, and extracts features to input into classifier


# X_train: (n_samples, 63), y_train: letter labels (well-lit images only)
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1, weights="uniform", metric="euclidean"))
#paramaters for grid search rather than fixed k=3
param_grid = {
    "kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 11],
    "kneighborsclassifier__weights": ["uniform", "distance"],
    "kneighborsclassifier__metric": ["euclidean", "manhattan", "cosine"],
}

#svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10))

# Commented out for now b/c these don't exist rn
# knn.fit(X_train, y_train)
# svm.fit(X_train, y_train)