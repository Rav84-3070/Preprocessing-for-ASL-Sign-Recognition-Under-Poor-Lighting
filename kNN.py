'''
ASL Image Processing Project
Team: Ryan McLister, Rafael Andres Valladares, Jack Robertson
Creation Date: 11/11/2026
'''

import numpy as np

import os
import urllib.request
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import MediaPipe

# function to represent the landmarks in vectorized form to input to kNN classifier as features. 
# function take the 21 landmarks mediapipe produces, translates the wrist as origin
    # scales so the handsize doesn't impact classification, and flattens to vector

'''Parameters: 21 landmark points from mediapipe, image shape to scale height and width (must be unprocessed image shape, no crop)
        boolean if we want to incoroporate z axis (depth)'''
# Returns landmarks as vector 
def landmarks_to_features(hand_landmarks, img_shape, use_z = True):

    #(21, 3) array: each point has x(width), y(height), and z(depth) from origin
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])

    pts[:,0] *= img_shape[1]            #scale point height and width by image height and width    
    pts[:,1] *= img_shape[0]            #necessary to do this b/c we want proportionality
    #z remains same scale

    pts -= pts[0]                       #make wrist the origin (wrist is pt 0)
    scale = np.linalg.norm(pts[9, :2])  #get scale (this is distance from wrist to middle finger - palm size)
    pts /= (scale + 1e-8)               #scale each point

    if not use_z:
        pts = pts[:,:2] 
    return pts.flatten()    #return either 63 pts (w/ z) or 42 pts (w/out z)


#Media pipe takes images, does drawing, and extracts features to input into classifier


# X_train: (n_samples, 63), y_train: letter labels (well-lit images only)
knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))
svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10))

# Commented out for now b/c these don't exist rn
# knn.fit(X_train, y_train)
# svm.fit(X_train, y_train)