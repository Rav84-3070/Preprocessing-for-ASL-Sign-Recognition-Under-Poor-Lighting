import pathlib
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib.pyplot as plt

from hand import get_landmarks, draw_landmarks

# ============================================================
# CONFIG
# ============================================================

DATA = pathlib.Path("Data")
TRAIN_DIR = DATA / "train"
VALID_DIR = DATA / "valid"
TEST_DIR = DATA / "test"
DEGRADED_DIR = DATA / "test_degredation"    
OUT_DIR = pathlib.Path("results")

SEED = 12
IMAGE_EXTS = {".jpg", ".jpeg"}

# ============================================================
# DATA LOADING
# ============================================================

# Group everything about an image into one stuct
@dataclass
class Sample:
    name: str                  # file stem, used to match images across folders
    img: np.ndarray            # BGR image from cv2.imread
    label: str                 # ground-truth letter
    box: tuple | None          # ground-truth hand box (x1, y1, x2, y2), or None


def parse_xml(xml_path):
    """Letter and first hand box from a Pascal VOC XML file."""
    obj = ET.parse(xml_path).getroot().find("object")
    label = obj.find("name").text
    b = obj.find("bndbox")
    box = tuple(int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
    return label, box   # Extract label and box from XML


def find_xml(img_path, label_dir):
    """XML with the same stem, or the same short name (e.g. 'A22'), else None."""
    for stem in (img_path.stem, img_path.stem.split("_")[0]):
        candidate = label_dir / f"{stem}.xml"
        if candidate.exists():
            return candidate # Match XML to Image
    return None 

def load_split(img_dir, label_dir=None):
    """Turns either 'train, valid, test', or degraded folder into list of Sample objects"""
    img_dir = pathlib.Path(img_dir)
    label_dir = pathlib.Path(label_dir) if label_dir else img_dir
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Folder not found: {img_dir.resolve()}")

    samples, missing_xml = [], 0
    for p in sorted(q for q in img_dir.iterdir() if q.suffix.lower() in IMAGE_EXTS):
        img = cv2.imread(str(p))
        if img is None:
            print(f"  could not read {p.name}, skipping")
            continue
        xml = find_xml(p, label_dir)
        if xml is not None:
            label, box = parse_xml(xml)
        else:
            label, box = p.name[0].upper(), None
            missing_xml += 1
        samples.append(Sample(p.stem, img, label, box))

    if missing_xml:
        print(f"  warning: {missing_xml}/{len(samples)} images in {img_dir} had no XML (no box)")
    return samples

# ============================================================
# SUMMARY + SANITY CHECKS
# ============================================================

def summarize(samples, title):
    """Prints how many image resolutions there are, 
    how many images get a box, and how many images per letter
    for given list of samples"""
    sizes = {s.img.shape[:2] for s in samples}
    with_box = sum(s.box is not None for s in samples)
    counts = Counter(s.label for s in samples)
    print(f"\n{title}: {len(samples)} images, {with_box} with boxes, "
          f"{len(sizes)} distinct sizes")
    print("  letters:", dict(sorted(counts.items())))


def short_key(name):
    """Helper function: Turn A22_jpg.rf.e07c.... into just A22 for printing"""
    return name.split("_")[0]


def check_overlap(a, b, a_name, b_name):
    """Flag images that appear in both splits (would inflate accuracy)."""
    shared = {short_key(s.name) for s in a} & {short_key(s.name) for s in b}
    if shared:
        print(f"  WARNING: {len(shared)} names appear in both {a_name} and {b_name}: "
              f"{sorted(shared)[:5]}...")
    else:
        print(f"  no shared names between {a_name} and {b_name}")


def plot_dataset_overview(samples, path, n=6):
    """Grid of images with their ground-truth box drawn on top."""
    idx = np.linspace(0, len(samples) - 1, n).astype(int)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 4.2))
    for ax, i in zip(axes, idx):
        s = samples[i]
        vis = cv2.cvtColor(s.img, cv2.COLOR_BGR2RGB).copy()
        if s.box is not None:
            x1, y1, x2, y2 = s.box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), max(3, vis.shape[1] // 200))
        ax.imshow(vis)
        ax.set_title(f"Letter {s.label}", fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)

# ============================================================
# OTSU HAND ISOLATION
# ============================================================

from Preprocessing_Methods import apply_otsu, apply_clahe   # Andres functions :)

def box_iou(a, b):
    """IoU of two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0

MIN_REGION_FRAC = 0.02      # ignore regions smaller than 2% of the image

def isolate_hand(img_bgr):
    """Otsu hand isolation. Returns (masked image, box, mask).
    Steps: blur -> apply_otsu -> open/close -> largest region.
    Otsu doesn't say which side is the hand, so both polarities are tried and the one
    whose largest region touches the image border least is called the hand
    (no ground truth is used). Failure returns (black image, None, empty mask)."""
    h, w = img_bgr.shape[:2]
    binary = apply_otsu(cv2.GaussianBlur(img_bgr, (5, 5), 0))
    k = max(3, int(0.01 * min(h, w)) | 1)                       # odd kernel, ~1% of image
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    best = None
    for polarity in (binary, 255 - binary):
        m = cv2.morphologyEx(polarity, cv2.MORPH_OPEN, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] < MIN_REGION_FRAC * h * w:
            continue
        comp = labels == i
        border = comp[0, :].sum() + comp[-1, :].sum() + comp[:, 0].sum() + comp[:, -1].sum()
        score = border / (2 * (h + w))
        if best is None or score < best[0]:
            best = (score, comp, stats[i])

    if best is None:
        return np.zeros_like(img_bgr), None, np.zeros((h, w), np.uint8)
    _, comp, st = best
    x, y, bw, bh = (int(v) for v in st[:4])
    mask = comp.astype(np.uint8) * 255
    masked = np.where(comp[..., None], img_bgr, 0).astype(np.uint8)
    return masked, (x, y, x + bw, y + bh), mask


def isolation_ious(samples, use_clahe=False):
    """IoU between the Otsu hand box and the dataset box for every sample with a box.
    If Otsu finds no region, the IoU is 0 (as in the proposal)."""
    ious = []
    for s in samples:
        if s.box is None:
            continue
        img = apply_clahe(s.img) if use_clahe else s.img
        _, box, _ = isolate_hand(img)
        ious.append(0.0 if box is None else box_iou(box, s.box))
    return np.array(ious)

# ---- preprocessing options: each maps a BGR image to the image MediaPipe will see ----
PREPROCESS = {
    "none":       lambda img: img,
    "clahe":      lambda img: apply_clahe(img),
    "otsu":       lambda img: isolate_hand(img)[0],                 # background blacked out
    "clahe+otsu": lambda img: isolate_hand(apply_clahe(img))[0],
}


def landmark_box(lms, img_shape):
    """Pixel box (x1, y1, x2, y2) around MediaPipe's 21 landmarks, clipped to the image."""
    h, w = img_shape[:2]
    xs = [p.x * w for p in lms]
    ys = [p.y * h for p in lms]
    return (int(max(0, min(xs))), int(max(0, min(ys))),
            int(min(w - 1, max(xs))), int(min(h - 1, max(ys))))


def mediapipe_ious(samples, fn):
    """Run preprocessing fn, then MediaPipe, and compare MediaPipe's landmark box to the
    dataset box. No hand found = IoU 0. Returns (ious, detected) for samples that have a box."""
    ious, detected = [], []
    for s in samples:
        if s.box is None:
            continue
        proc = fn(s.img)
        lms = get_landmarks(proc)
        if lms is None:
            ious.append(0.0)
            detected.append(False)
        else:
            ious.append(box_iou(landmark_box(lms, proc.shape), s.box))
            detected.append(True)
    return np.array(ious), np.array(detected)


def check_hand_isolation(samples, path, n=4):
    """One row per preprocessing option, two panels per example image.
    Left:  the image MediaPipe saw (Otsu rows have the background blacked out), with the
           dataset box (green), MediaPipe's landmark box (blue), and its IoU in the title.
    Right: the landmarks MediaPipe found, or 'no hand found' (IoU 0)."""
    idx = np.linspace(0, len(samples) - 1, n).astype(int)
    names = list(PREPROCESS)
    fig, axes = plt.subplots(len(names), 2 * n, figsize=(2.6 * 2 * n, 3.9 * len(names)))
    for c, i in enumerate(idx):
        s = samples[i]
        for r, name in enumerate(names):
            proc = PREPROCESS[name](s.img)
            vis = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB).copy()
            t = max(3, vis.shape[1] // 200)
            if s.box is not None:
                cv2.rectangle(vis, s.box[:2], s.box[2:], (0, 255, 0), t)

            lms = get_landmarks(proc)
            if lms is not None:
                box = landmark_box(lms, proc.shape)
                cv2.rectangle(vis, box[:2], box[2:], (0, 0, 255), t)
                iou = box_iou(box, s.box) if s.box is not None else 0.0
                side, _ = draw_landmarks(proc)
                side_title = "MediaPipe landmarks"
            else:
                iou = 0.0
                side = np.full((*proc.shape[:2], 3), 255, np.uint8)
                side_title = "no hand found"

            axes[r, 2 * c].imshow(vis)
            axes[r, 2 * c].set_title(f"{s.label}  IoU {iou:.2f}", fontsize=9)
            axes[r, 2 * c + 1].imshow(side)
            axes[r, 2 * c + 1].set_title(side_title, fontsize=9)
            if c == 0:
                axes[r, 0].set_ylabel(name, fontsize=11)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)

# ============================================================
# MAIN 
# ============================================================

if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    train = load_split(TRAIN_DIR)
    valid = load_split(VALID_DIR)
    test = load_split(TEST_DIR)
    degraded = load_split(DEGRADED_DIR, label_dir=TEST_DIR)

    summarize(train, "train")
    summarize(valid, "valid")
    summarize(test, "test (original)")
    summarize(degraded, "test (degraded)")

    print("\nChecks:")
    check_overlap(train, test, "train", "test")
    check_overlap(valid, test, "valid", "test")
    same = {s.name for s in test} == {s.name for s in degraded}
    print("  degraded set matches test set filenames:", same)

    plot_dataset_overview(test, OUT_DIR / "dataset_overview.png")
    print(f"\nSaved {OUT_DIR / 'dataset_overview.png'}")
    
    # Otsu Test
    print("\nMediaPipe box vs dataset box, after each preprocessing option:")
    for cond, samples in [("original", test), ("degraded", degraded)]:
        for name, fn in PREPROCESS.items():
            ious, det = mediapipe_ious(samples, fn)
            found = ious[det]
            print(f"  {name:11s} {cond:9s} detected {det.mean():4.0%}   "
                  f"mean IoU {ious.mean():.2f} (among detected: {found.mean() if len(found) else float('nan'):.2f})   "
                  f"IoU>=0.5: {(ious >= 0.5).mean():.0%}")
    check_hand_isolation(degraded, OUT_DIR / "hand_isolation_check.png")