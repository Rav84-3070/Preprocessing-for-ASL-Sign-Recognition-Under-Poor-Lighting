import cv2
import numpy as np
from skimage.filters import threshold_local
from scipy import ndimage as ndi

TESTDIR = "./Image_Testing"

# ----- HELPER FUNCTIONS -----
def lut_gamma(gamma):
    """s = 255 * (r/255)**gamma"""
    
    r = np.arange(256, dtype=np.float64)
    s = 255 * (r / 255) ** gamma
    return np.round(s).clip(0, 255).astype(np.uint8)

def apply_lut(img, lut):
    """Apply a 256-entry LUT to a uint8 image. One line; no Python loop.

    Returns
    -------
    uint8 ndarray, same shape as img
    """
    # fancy indexing.
    return lut[img]

# ----- PREPROCESSING METHODS -----
def apply_equalization(img_bgr):
    img_yuv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

def apply_clahe(img_bgr, clip=2.0, tile=(8, 8)):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

def apply_otsu(img_bgr):

    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


    # Normalized histogram
    p = np.bincount(img.flatten(), minlength=256) / img.size

    # Threshold calculations
    w0 = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_T = mu[-1]

    # Add small value to avoid division by zero
    sigma_B_squared = (mu_T * w0 - mu) ** 2 / (w0 * (1 - w0) + 1e-10)

    # Set sigbma_B_squared to 0 where w0 is 0
    sigma_B_squared[w0 == 0] = 0

    # Find the threshold that maximizes sigma_B_squared
    threshold = int(np.argmax(sigma_B_squared))

    # Apply the threshold to create a binary image
    _, otsu_custom_img = cv2.threshold(img, threshold, 255, cv2.THRESH_BINARY)

    return otsu_custom_img

def apply_local_threshold(img, block_size=301, offset=2, r=2):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    # Local threshold
    Local_threshold = threshold_local(img, block_size, offset=offset)
    Local_mask = img > Local_threshold

    # Fill holes
    filled_mask = ndi.binary_fill_holes(Local_mask)

    # Create a disk-shaped structuring element
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    # Open with disk(2)
    opened_mask = cv2.morphologyEx(filled_mask.astype(np.uint8), cv2.MORPH_OPEN, disk)

    # Return as bool mask
    return opened_mask.astype(bool)

def apply_gamma_correction(img_bgr, gamma):
    lut = lut_gamma(gamma)
    return apply_lut(img_bgr, lut)



# ----- TESTING -----
if __name__ == "__main__":
    # Load an image
    img_bgr = cv2.imread(f"{TESTDIR}/sign_degraded.jpg")

    # Apply CLAHE
    clahe_img = apply_clahe(img_bgr)
    cv2.imwrite(f"{TESTDIR}/sign_clahe.jpg", clahe_img)

    # Apply Otsu's thresholding
    otsu_img = apply_otsu(img_bgr)
    cv2.imwrite(f"{TESTDIR}/sign_otsu.jpg", otsu_img)

    # Apply Otsu's thresholding using the custom function
    otsu_custom_img = apply_otsu(img_bgr)
    cv2.imwrite(f"{TESTDIR}/sign_otsu_custom.jpg", otsu_custom_img)

    # Apply local thresholding
    local_threshold_img = apply_local_threshold(img_bgr, block_size=301, offset=2, r=2)
    cv2.imwrite(f"{TESTDIR}/sign_local_threshold.jpg", (local_threshold_img * 255).astype(np.uint8))









