import albumentations as A
import cv2
import pathlib


TEST_DIR = pathlib.Path('./Data/test')
RAND_SHADOW_DIR = pathlib.Path('./Data/test_rand_shadow')


pipeline = A.Compose([
    A.PlasmaShadow(shadow_intensity_range = (0.7, 1.0), roughness = 2, p=1),
    #A.RandomBrightnessContrast(p=1),
], seed=12)

image = cv2.cvtColor(cv2.imread(str(TEST_DIR / "A22_jpg.rf.474a8b9d6943e994f4f315c32a4990ff.jpg")), cv2.COLOR_BGR2RGB)
degraded = pipeline(image=image)["image"]
cv2.imwrite("sign_degraded.jpg", cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR))














