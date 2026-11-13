import albumentations as A
import cv2
import pathlib


TEST_DIR = pathlib.Path('Data/test')
RAND_SHADOW_DIR = pathlib.Path('Data/test_rand_shadow')


pipeline = A.Compose([
    A.RandomShadow(p=1),
    A.RandomBrightnessContrast(p=1),
], seed=42)

image = cv2.cvtColor(cv2.imread(str(TEST_DIR / "A22_jpg.rf.e07c87f586560ff675e40489e85c5f9b.jpg")), cv2.COLOR_BGR2RGB)
degraded = pipeline(image=image)["image"]
cv2.imwrite("sign_degraded.jpg", cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR))




import cv2










