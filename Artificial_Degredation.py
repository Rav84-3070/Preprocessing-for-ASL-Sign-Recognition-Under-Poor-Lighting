import albumentations as A
import cv2
import pathlib


TEST_DIR = pathlib.Path('./Data/test')
RAND_SHADOW_DIR = pathlib.Path('./Data/test_degredation')

IMAGE_EXTENSIONS = {'.jpg', '.jpeg'}
JPEG_QUALITY = 95


def build_pipeline(seed=12, n_illumination=5):

    return A.Compose([

        # Global Degradations
        A.RandomBrightnessContrast(brightness_limit=(-0.2, 0), contrast_limit=(-0.2, 0), p=1),

        # Uneven Lighting
        *[A.Illumination(intensity_range=(0.2, 0.2), mode='linear', effect_type='darken',
                         angle_range=(180, 180), p=.9)
          for _ in range(n_illumination)],

        # Shadows
        A.PlasmaShadow(shadow_intensity_range=(0.4, 0.6), plasma_size=500, roughness=0.5, p=.65),

    ], seed=seed)


def degrade_folder(src_dir, dst_dir, pipeline):
    """Apply the pipeline to every .jpg in src_dir (including subfolders)
    and save results to dst_dir, keeping the same folder structure and filenames."""
    src_dir = pathlib.Path(src_dir)
    dst_dir = pathlib.Path(dst_dir)

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source folder not found: {src_dir.resolve()}")

    # Sorted so images are always processed in the same order. With a fixed seed,
    # this means each image gets the same degradation on every run.
    image_paths = sorted(p for p in src_dir.rglob('*')
                         if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    if not image_paths:
        print(f"No .jpg files found in {src_dir.resolve()}")
        return

    saved, failed = 0, []

    for i, src_path in enumerate(image_paths, start=1):
        bgr = cv2.imread(str(src_path))
        if bgr is None:
            failed.append(src_path)
            continue

        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        degraded = pipeline(image=image)["image"]

        dst_path = dst_dir / src_path.relative_to(src_dir)
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        ok = cv2.imwrite(str(dst_path), cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR),
                         [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            saved += 1
        else:
            failed.append(src_path)

        if i % 100 == 0 or i == len(image_paths):
            print(f"Processed {i}/{len(image_paths)}")

    print(f"\nSaved {saved} images to {dst_dir.resolve()}")
    if failed:
        print(f"{len(failed)} images could not be read or written:")
        for p in failed:
            print("  ", p)


if __name__ == '__main__':
    pipeline = build_pipeline(seed=12, n_illumination=5)
    degrade_folder(TEST_DIR, RAND_SHADOW_DIR, pipeline)