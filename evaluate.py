import pathlib
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib.pyplot as plt

from hand import get_landmarks, draw_landmarks

import math
from kNN import landmarks_to_features, knn    # Ryan's feature function and kNN pipeline
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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

RUN_SWEEP = True                 # the sweeps are slow; set False to skip them
SWEEP_STRIDE = 2                 # 2 = use every other validation image (faster)
OTSU_SWEEP_AT = ("gamma", 3.0)   # degradation used for tuning the Otsu settings

CLASSIFIER = "svm"               # "svm" or "knn": the classifier every experiment uses
SVM_PARAMS = {"C": 100, "gamma": 0.001, "kernel": "rbf"}   # best from the grid search in classifier.py (same as SVM.py)
RUN_DIR = OUT_DIR / CLASSIFIER   # sweep plot, story figures and cache for this classifier, so svm and knn never overwrite each other
CLAHE_SETTINGS = dict(clip=2.0, tile=8, blend=1.0)   # the CLAHE used everywhere: clip limit, tiles per side, blend (1 = full CLAHE, 0.5 = half mixed back with the original). Set it from the CLAHE sweep.
RUN_CLAHE_SWEEP = True           # try many CLAHE settings on the validation set (slow)
CLAHE_SWEEP_STRIDE = 3           # 3 = every third validation image
CLAHE_GRID = dict(clip=[0.5, 1.0, 2.0, 4.0], tile=[2, 4, 8], blend=[0.5, 1.0])
CLAHE_SWEEP_CONDITIONS = [("gamma", 1.0), ("gamma", 2.0), ("gamma", 3.0), ("shade_wide", 0.9)]   # lit photos first, then degradations that hurt the baseline
TRAIN_FEATS = OUT_DIR / "train_feats.npz"   # landmark features of the training images, saved once and shared by both classifiers


RUN_STORIES = True               # make the example figures (trains the classifier if the sweeps didn't)
STORY_PER_CAT = 1                # examples per category in each story figure
CACHE_DIR = RUN_DIR / "cache"      # saved results and key images, so figures can be redrawn
CACHE_MAX_SIDE = 640             # longest side (pixels) of the saved copies of the images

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

def isolate_hand(img_bgr, blur=5, morph_frac=0.01, grow_frac=0.0, bg_dim=0.0, keep=1): 
    """Otsu hand isolation. Returns (masked image, box, mask).
    Steps: blur -> apply_otsu -> open/close -> largest region.
    Otsu doesn't say which side is the hand, so both polarities are tried and the one
    whose largest region touches the image border least is called the hand
    (no ground truth is used). Failure returns (black image, None, empty mask)."""

    h, w = img_bgr.shape[:2]
    src = cv2.GaussianBlur(img_bgr, (blur, blur), 0) if blur >= 3 else img_bgr   # blur
    binary = apply_otsu(src)                                                    
    k = max(3, int(morph_frac * min(h, w)) | 1)            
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

            order = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1]
            keepers = [int(j) for j in order[:keep]
                       if stats[j, cv2.CC_STAT_AREA] >= MIN_REGION_FRAC * h * w]

            best = (score, comp, stats[i], labels, keepers) 

    if best is None:
        return np.zeros_like(img_bgr), None, np.zeros((h, w), np.uint8)
    _, comp, st, labels, keepers = best                            
    mask = np.isin(labels, keepers).astype(np.uint8) * 255           
    if grow_frac > 0:
        g = max(3, int(grow_frac * min(h, w)) | 1)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))

    x, y, bw, bh = cv2.boundingRect(mask)                          
    masked = np.where((mask > 0)[..., None], img_bgr, img_bgr * bg_dim).astype(np.uint8)
    return masked, (x, y, x + bw, y + bh), mask


def isolation_ious(samples, use_clahe=False):
    """IoU between the Otsu hand box and the dataset box for every sample with a box.
    If Otsu finds no region, the IoU is 0 (as in the proposal)."""
    ious = []
    for s in samples:
        if s.box is None:
            continue
        img = clahe_with(s.img, **CLAHE_SETTINGS) if use_clahe else s.img
        _, box, _ = isolate_hand(img)
        ious.append(0.0 if box is None else box_iou(box, s.box))
    return np.array(ious)

def clahe_with(img, clip=2.0, tile=8, blend=1.0):
    """CLAHE (Raf's apply_clahe) with `tile` x `tile` tiles. blend 1 = full CLAHE; blend 0.5 mixes
    it half-and-half with the original image, which keeps the extra contrast but is gentler."""
    out = apply_clahe(img, clip, (tile, tile))
    if blend >= 1.0:
        return out
    return cv2.addWeighted(out, blend, img, 1.0 - blend, 0)


# ---- preprocessing options: each maps a BGR image to the image MediaPipe will see ----
PREPROCESS = {
    "none":       lambda img: img,
    "clahe":      lambda img: clahe_with(img, **CLAHE_SETTINGS),
    "otsu":       lambda img: isolate_hand(img)[0],                 # background blacked out
    "clahe+otsu": lambda img: isolate_hand(clahe_with(img, **CLAHE_SETTINGS))[0],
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
# CLASSIFIER (svm or knn, chosen by CLASSIFIER in the config)
# ============================================================
def make_classifier():
    """A fresh, untrained classifier. Anything with fit(X, y) and predict(X) works here."""
    if CLASSIFIER == "svm":
        return make_pipeline(StandardScaler(), SVC(**SVM_PARAMS))
    if CLASSIFIER == "knn":
        return clone(knn)
    raise ValueError(f'CLASSIFIER must be "svm" or "knn", not {CLASSIFIER!r}')


def train_features(train, path=TRAIN_FEATS):
    """Landmark features and letters of the training images. MediaPipe is the slow part, so they
    are saved once and reused (by both classifiers) as long as the training images are the same.
    Delete the file if landmarks_to_features changes."""
    names = np.array([s.name for s in train])
    path = pathlib.Path(path)
    if path.exists():
        d = np.load(path)
        if d["names"].shape == names.shape and (d["names"] == names).all():
            print(f"  using saved training features from {path}")
            return d["X"], d["y"]
    X, y = [], []
    for s in train:
        lms = get_landmarks(s.img)
        if lms is not None:
            X.append(landmarks_to_features(lms, s.img.shape))
            y.append(s.label)
    X, y = np.array(X), np.array(y)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=X, y=y, names=names)
    print(f"  landmarks found in {len(X)}/{len(train)} training images, saved to {path}")
    return X, y


def train_classifier(train):
    """Fit the chosen classifier on landmark features of the well-lit, unprocessed training images."""
    X, y = train_features(train)
    model = make_classifier()
    model.fit(X, y)
    print(f"  {CLASSIFIER} trained on {len(X)}/{len(train)} images")
    return model


# ============================================================
# DEGRADATION SWEEP
# ============================================================
def gamma_degrade(img, gamma):
    """gamma > 1 darkens, gamma < 1 washes the image out, gamma = 1 does nothing."""
    return (255 * (img / 255.0) ** gamma).astype(np.uint8)


def shade_degrade(img, strength, reach=1.0):                          ########################### CHANGED: new `reach` setting
    """Darkens the left edge by `strength` (0-1), fading to no change at the right edge.
    reach = 1 is a straight fade (the old behaviour). reach > 1 pushes the shadow further
    across the image so it lands on the hand, e.g. strength 0.9 with reach 3 leaves the
    middle of the image at about 30% brightness."""
    w = img.shape[1]
    if reach == 1.0:
        ramp = np.linspace(1 - strength, 1, w)[None, :, None]
    else:                                                           
        x = np.linspace(0, 1, w)
        ramp = (1 - strength * (1 - x) ** (1 / reach))[None, :, None]
    return (img * ramp).astype(np.uint8)


DEGRADATIONS = {                       # family: (function, intensity levels)
    "gamma": (gamma_degrade, [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0]),
    "shade": (shade_degrade, [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95]),   
    "shade_wide": (lambda img, strength: shade_degrade(img, strength, reach=3.0), [0.5, 0.7, 0.9]),   # shadow reaches the hand
}
NEUTRAL = {"gamma": 1.0, "shade": 0.0, "shade_wide": None}  # the level that leaves the image unchanged


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - half, c + half


def score_image(proc, s, model):
    """MediaPipe on one processed image. Returns (detected, iou, correct).
    No hand found = IoU 0 and wrong."""
    lms = get_landmarks(proc)
    if lms is None:
        return False, 0.0, False
    iou = box_iou(landmark_box(lms, proc.shape), s.box) if s.box is not None else 0.0
    correct = False
    if model is not None:
        correct = str(model.predict([landmarks_to_features(lms, proc.shape)])[0]) == s.label
    return True, iou, correct


def summarize_runs(runs):
    n = len(runs)
    det = [r[0] for r in runs]
    return dict(n=n, det=sum(det) / n, det_k=sum(det),
                iou=float(np.mean([r[1] for r in runs])),
                acc=sum(r[2] for r in runs) / n, acc_k=sum(r[2] for r in runs),
                detected=det)


def run_sweep(samples, model=None, stride=1, families=None):
    """results[family][level][method] -> summary dict. The degradation is applied once per
    image and level, then every preprocessing option in PREPROCESS is tried on it."""
    samples = samples[::stride]
    results = {}
    for fam, (fn, levels) in DEGRADATIONS.items():
        if families and fam not in families:
            continue
        results[fam] = {}
        for lvl in levels:
            runs = {m: [] for m in PREPROCESS}
            for s in samples:
                deg = fn(s.img, lvl)
                for name, pre in PREPROCESS.items():
                    runs[name].append(score_image(pre(deg), s, model))
            results[fam][lvl] = {m: summarize_runs(r) for m, r in runs.items()}
            d = results[fam][lvl]
            print(f"  {fam} {lvl}: detection " +
                  "  ".join(f"{m} {d[m]['det']:.0%}" for m in PREPROCESS))
    return results


def print_sweep(results, with_acc=True):
    methods = list(PREPROCESS)
    blocks = [("det", "Hand detection rate", "{:>11.0%}"),
              ("iou", "Mean IoU (MediaPipe box vs dataset box; missed hand = 0)", "{:>11.2f}")]
    if with_acc:
        blocks.append(("acc", "Gesture accuracy (missed hand = wrong)", "{:>11.0%}"))
    for fam, levels in results.items():
        for key, title, fmt in blocks:
            print(f"\n[{fam}] {title}")
            print(f"{'level':>9s}" + "".join(f"{m:>12s}" for m in methods))
            for lvl, d in levels.items():
                tag = " (none)" if lvl == NEUTRAL[fam] else ""
                print(f"{str(lvl) + tag:>9s}" + "".join(" " + fmt.format(d[m][key]) for m in methods))
        print(f"\n[{fam}] Images rescued / lost vs no preprocessing (detection)")
        print(f"{'level':>9s}" + "".join(f"{m:>12s}" for m in methods if m != 'none'))
        for lvl, d in levels.items():
            base = d["none"]["detected"]
            cells = []
            for m in methods:
                if m == "none":
                    continue
                got = d[m]["detected"]
                rescued = sum(1 for b, g in zip(base, got) if not b and g)
                lost = sum(1 for b, g in zip(base, got) if b and not g)
                cells.append(f"{'+%d/-%d' % (rescued, lost):>12s}")
            print(f"{str(lvl):>9s}" + "".join(cells))


def plot_sweep(results, path, with_acc=True):
    colors = {"none": "#555555", "clahe": "#2a7fbf", "otsu": "#d9694a", "clahe+otsu": "#8e5ab8"}
    metrics = [("det", "Hand detection rate", True), ("iou", "Mean IoU", False)]
    if with_acc:
        metrics.append(("acc", "Gesture accuracy", True))
    fams = list(results)
    fig, axes = plt.subplots(len(fams), len(metrics), figsize=(5 * len(metrics), 3.8 * len(fams)),
                             squeeze=False)
    for r, fam in enumerate(fams):
        levels = list(results[fam])
        xs = np.arange(len(levels))
        labels = [f"{l}\n(none)" if l == NEUTRAL[fam] else str(l) for l in levels]
        for c, (key, title, band) in enumerate(metrics):
            ax = axes[r, c]
            for m in PREPROCESS:
                ys = np.array([results[fam][l][m][key] for l in levels])
                ax.plot(xs, ys, marker="o", color=colors[m], label=m)
                if band:
                    k_key = "det_k" if key == "det" else "acc_k"
                    lo = [wilson(results[fam][l][m][k_key], results[fam][l][m]["n"])[0] for l in levels]
                    hi = [wilson(results[fam][l][m][k_key], results[fam][l][m]["n"])[1] for l in levels]
                    ax.fill_between(xs, lo, hi, color=colors[m], alpha=0.10)
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_ylim(0, 1)
            ax.set_title(f"{title}  [{fam}]", fontsize=10)
            ax.set_xlabel("gamma (<1 brighter, >1 darker)" if fam == "gamma"
                          else "shadow strength on the left side")
            ax.grid(alpha=0.3)
            if r == 0 and c == 0:
                ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================
# OTSU PARAMETER SWEEP
# ============================================================
OTSU_GRID = dict(grow_frac=[0.0, 0.05, 0.10],      # grow the mask outward
                 bg_dim=[0.0, 0.3, 0.6],           # 0 = black background, 1 = untouched
                 keep=[1, 3])                      # number of largest regions kept


def sweep_otsu_params(samples, family, level, model=None, stride=1):
    """Try Otsu settings on one degradation. Prints the settings ranked by mean IoU,
    with no-preprocessing and CLAHE rows for reference. 'mask IoU' is the Otsu mask box
    against the dataset box (the segmentation itself, before MediaPipe)."""
    samples = samples[::stride]
    fn = DEGRADATIONS[family][0]
    degraded = [(fn(s.img, level), s) for s in samples]

    def run(pre):
        runs = [score_image(pre(img), s, model) for img, s in degraded]
        return summarize_runs(runs)

    def mask_iou(**kw):
        vals = []
        for img, s in degraded:
            _, box, _ = isolate_hand(img, **kw)
            vals.append(0.0 if (box is None or s.box is None) else box_iou(box, s.box))
        return float(np.mean(vals))

    rows = []
    for g in OTSU_GRID["grow_frac"]:
        for d in OTSU_GRID["bg_dim"]:
            for kp in OTSU_GRID["keep"]:
                kw = dict(grow_frac=g, bg_dim=d, keep=kp)
                r = run(lambda img, kw=kw: isolate_hand(img, **kw)[0])
                rows.append((r["iou"], g, d, kp, r, mask_iou(**kw)))
    rows.sort(key=lambda t: -t[0])

    print(f"\nOtsu settings on {family} = {level} ({len(degraded)} images), best first")
    print(f"{'grow':>6s} {'dim':>5s} {'keep':>5s} {'detect':>8s} {'IoU':>6s} {'acc':>6s} {'mask IoU':>9s}")
    for iou, g, d, kp, r, mi in rows:
        print(f"{g:6.2f} {d:5.1f} {kp:5d} {r['det']:8.0%} {iou:6.2f} {r['acc']:6.0%} {mi:9.2f}")
    for name in ("none", "clahe"):
        r = run(PREPROCESS[name])
        print(f"{'ref: ' + name:>17s} {r['det']:8.0%} {r['iou']:6.2f} {r['acc']:6.0%}")
    return rows

import csv
import pickle

GT_COLOR = (0, 255, 0)          # dataset box
MP_COLOR = (255, 140, 0)        # MediaPipe landmark box
OTSU_COLOR = (255, 40, 40)      # box around the region Otsu kept
LM_COLOR = (0, 220, 255)        # landmark skeleton

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
              (18, 19), (19, 20), (0, 17)]      # standard MediaPipe hand skeleton

STAGES = {                       # which processing stages each story figure shows, top to bottom
    "clahe":      ["none", "clahe"],
    "otsu":       ["none", "otsu"],
    "clahe+otsu": ["none", "clahe", "clahe+otsu"],
}
STAGE_LABEL = {"none": "no preprocessing", "clahe": "after CLAHE",
               "otsu": "after Otsu\n(background removed)", "clahe+otsu": "after CLAHE + Otsu"}
METHOD_TITLE = {"clahe": "CLAHE", "otsu": "Otsu masking", "clahe+otsu": "CLAHE + Otsu"}
CATEGORY_COLOR = {"helped": "#2e9e5b", "hurt": "#d64545", "both right": "#6b7280", "both wrong": "#6b7280"}
CATEGORY_NOTE = {"helped": "wrong -> right", "hurt": "right -> wrong",
                 "both right": "right either way", "both wrong": "wrong either way"}
VERDICT_COLOR = {"right": "#1f9d55", "wrong": "#d64545", "none": "#4b5563"}   # label backgrounds


def _shrink(img, max_side=640):
    """Downscale for plotting so the figures stay light. Returns (image, scale factor)."""
    h, w = img.shape[:2]
    f = min(1.0, max_side / max(h, w))
    if f < 1.0:
        img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return img, f


def _slug(tag):
    return "".join(ch if ch.isalnum() else "_" for ch in tag.lower()).strip("_")


def save_pickle(obj, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path):
    """Returns None if the file does not exist."""
    path = pathlib.Path(path)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def load_story_cache(cache_dir=CACHE_DIR):
    """{set name: [record, ...]} from the cache, or {} if nothing has been saved yet."""
    return load_pickle(pathlib.Path(cache_dir) / "story_records.pkl") or {}


def save_story_records(tag, records, cache_dir=CACHE_DIR):
    """Add or replace one set in the cache, then rewrite the flat CSV."""
    cache_dir = pathlib.Path(cache_dir)
    allrec = load_story_cache(cache_dir)
    allrec[tag] = records
    save_pickle(allrec, cache_dir / "story_records.pkl")
    cols = ["set", "method", "name", "label", "detected", "pred", "correct", "iou",
            "mp_box", "gt_box", "otsu_box", "thumb"]
    with open(cache_dir / "story_records.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for recs in allrec.values():
            for r in recs:
                w.writerow([r[c] for c in cols])


def collect_story_data(samples, degrade, tag, model, cache_dir=CACHE_DIR):
    """Degrade every image, run each PREPROCESS option, MediaPipe and the classifier once, and
    keep what the figures need (see the cache description above). A small JPEG of the image
    MediaPipe saw is written for every record. A missed hand counts as wrong, IoU 0."""
    cache_dir = pathlib.Path(cache_dir)
    slug = _slug(tag)
    records, done = [], 0
    for s in samples:
        if s.box is None:
            continue
        deg = degrade(s.img)
        H, W = s.img.shape[:2]
        for method in PREPROCESS:
            otsu_box = None
            if method == "otsu":
                proc, otsu_box, _ = isolate_hand(deg)
            elif method == "clahe+otsu":
                proc, otsu_box, _ = isolate_hand(clahe_with(deg, **CLAHE_SETTINGS))
            else:
                proc = PREPROCESS[method](deg)
            lms = get_landmarks(proc)

            rel = f"thumbs/{slug}/{method.replace('+', '_')}/{s.name}.jpg"
            (cache_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            small, _ = _shrink(proc, CACHE_MAX_SIDE)
            cv2.imwrite(str(cache_dir / rel), small, [cv2.IMWRITE_JPEG_QUALITY, 90])

            rec = dict(set=tag, method=method, name=s.name, label=s.label, gt_box=s.box,
                       hw=(H, W), otsu_box=otsu_box, detected=lms is not None, pred=None,
                       correct=False, iou=0.0, mp_box=None, landmarks=None, thumb=rel)
            if lms is not None:
                rec["landmarks"] = [(p.x, p.y, p.z) for p in lms]
                rec["mp_box"] = landmark_box(lms, proc.shape)
                rec["iou"] = box_iou(rec["mp_box"], s.box)
                if model is not None:
                    rec["pred"] = str(model.predict([landmarks_to_features(lms, proc.shape)])[0])
                    rec["correct"] = rec["pred"] == s.label
            records.append(rec)
        done += 1
        if done % 20 == 0:
            print(f"    {tag}: {done}/{len(samples)} images")
    return records


def _by_image(records):
    """{image name: {method: record}}"""
    out = {}
    for r in records:
        out.setdefault(r["name"], {})[r["method"]] = r
    return out


def _rows(by_img):
    """One row per image that has every option: detected / IoU / correct for each option."""
    rows = []
    for name, d in by_img.items():
        if all(m in d for m in PREPROCESS):
            rows.append(dict(name=name,
                             det={m: d[m]["detected"] for m in PREPROCESS},
                             iou={m: d[m]["iou"] for m in PREPROCESS},
                             correct={m: d[m]["correct"] for m in PREPROCESS}))
    return rows


def _inside(box, w, h, t):
    """Pull a box in from the image border so its lines are drawn completely, not half cut off."""
    m = t // 2 + 1
    x1, y1, x2, y2 = box
    return (min(max(x1, m), w - 1 - m), min(max(y1, m), h - 1 - m),
            min(max(x2, m), w - 1 - m), min(max(y2, m), h - 1 - m))


def _render_panel(ax, rec, cache_dir=CACHE_DIR):
    """Draw one saved record: the image MediaPipe saw, dataset box (green), Otsu region box (red,
    Otsu stages only), landmarks (cyan), MediaPipe's box (orange), and a label with the letter
    the classifier guessed and whether it is right. Needs no MediaPipe or classifier."""
    bgr = cv2.imread(str(pathlib.Path(cache_dir) / rec["thumb"]))
    vis = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    sh, sw = vis.shape[:2]
    f = sw / rec["hw"][1]
    t = max(2, sw // 250)
    sc = lambda b: _inside(tuple(int(v * f) for v in b), sw, sh, t)   # scaled, and kept inside the image
    if rec["gt_box"] is not None:
        cv2.rectangle(vis, sc(rec["gt_box"])[:2], sc(rec["gt_box"])[2:], GT_COLOR, t)
    if rec["otsu_box"] is not None:
        cv2.rectangle(vis, sc(rec["otsu_box"])[:2], sc(rec["otsu_box"])[2:], OTSU_COLOR, t)
    if rec["landmarks"] is not None:
        pts = [(int(x * sw), int(y * sh)) for x, y, _ in rec["landmarks"]]
        for a, b in HAND_EDGES:
            cv2.line(vis, pts[a], pts[b], LM_COLOR, t)
        for pt in pts:
            cv2.circle(vis, pt, t + 1, (255, 255, 255), -1)
        cv2.rectangle(vis, sc(rec["mp_box"])[:2], sc(rec["mp_box"])[2:], MP_COLOR, t)

    if not rec["detected"]:
        text, verdict = "no hand found", "none"
    elif rec["pred"] is None:
        text, verdict = f"IoU {rec['iou']:.2f}", "none"
    else:
        verdict = "right" if rec["correct"] else "wrong"
        text = f"predicted: {rec['pred']}  ({verdict})\nIoU {rec['iou']:.2f}"
    ax.imshow(vis)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=10,
            fontweight="bold", color="white",
            bbox=dict(facecolor=VERDICT_COLOR[verdict], alpha=0.92, pad=3, edgecolor="none"))


def _legend(fig):
    from matplotlib.lines import Line2D
    c = lambda rgb: tuple(v / 255 for v in rgb)
    fig.legend(handles=[Line2D([0], [0], color=c(GT_COLOR), lw=3, label="dataset box"),
                        Line2D([0], [0], color=c(MP_COLOR), lw=3, label="MediaPipe box"),
                        Line2D([0], [0], color=c(OTSU_COLOR), lw=3, label="region Otsu kept"),
                        Line2D([0], [0], color=c(LM_COLOR), lw=3, label="hand landmarks")],
               loc="lower center", ncol=4, fontsize=9, frameon=False)


def pick_examples(rows, method, per_cat=1):
    """Pick example images by what `method` did to the classifier's answer, compared with no
    preprocessing: helped (wrong -> right), hurt (right -> wrong), both right, both wrong.
    Helped/hurt prefer the biggest IoU change; both wrong is picked at random (fixed seed)."""
    rng = np.random.default_rng(SEED)
    cats = {"helped": [], "hurt": [], "both right": [], "both wrong": []}
    for r in rows:
        b, m = r["correct"]["none"], r["correct"][method]
        ib, im = r["iou"]["none"], r["iou"][method]
        if m and not b:
            cats["helped"].append((im - ib, r))
        elif b and not m:
            cats["hurt"].append((ib - im, r))
        elif b and m:
            cats["both right"].append((min(ib, im), r))
        else:
            cats["both wrong"].append((rng.random(), r))
    picks = []
    for cat, items in cats.items():
        items.sort(key=lambda t: -t[0])
        picks += [(cat, r) for _, r in items[:per_cat]]
    return picks


def plot_method_story(by_img, rows, tag, method, path, cache_dir=CACHE_DIR, per_cat=1):
    """One figure for one method: columns = example images (helped / hurt / both right / both
    wrong), rows = processing stages. Every panel says which letter the classifier guessed.
    The title gives the overall numbers for the whole set."""
    picks = pick_examples(rows, method, per_cat)
    if not picks:
        print(f"    no examples for {method} on {tag}, skipping")
        return
    stages = STAGES[method]
    fig, axes = plt.subplots(len(stages), len(picks), squeeze=False,
                             figsize=(max(3.3 * len(picks), 10.5), 5.0 * len(stages) + 1.5))
    for c, (cat, r) in enumerate(picks):
        for k, stage in enumerate(stages):
            _render_panel(axes[k, c], by_img[r["name"]][stage], cache_dir)
            if c == 0:
                axes[k, 0].set_ylabel(STAGE_LABEL[stage], fontsize=11)
        axes[0, c].set_title(f"{cat.upper()}  ({CATEGORY_NOTE[cat]})\ntrue letter: "
                             f"{by_img[r['name']]['none']['label']}",
                             color=CATEGORY_COLOR[cat], fontsize=11, fontweight="bold")

    n = len(rows)
    acc_a = np.mean([r["correct"]["none"] for r in rows])
    acc_b = np.mean([r["correct"][method] for r in rows])
    det_a = np.mean([r["det"]["none"] for r in rows])
    det_b = np.mean([r["det"][method] for r in rows])
    iou_a = np.mean([r["iou"]["none"] for r in rows])
    iou_b = np.mean([r["iou"][method] for r in rows])
    helped = sum(1 for r in rows if r["correct"][method] and not r["correct"]["none"])
    hurt = sum(1 for r in rows if r["correct"]["none"] and not r["correct"][method])
    fig.suptitle(f"{METHOD_TITLE[method]} on {tag}\n"
                 f"All {n} images: letter guessed correctly {acc_a:.0%} -> {acc_b:.0%}   "
                 f"(helped {helped} images, hurt {hurt})\n"
                 f"Hand found {det_a:.0%} -> {det_b:.0%}, mean IoU {iou_a:.2f} -> {iou_b:.2f}\n"
                 f"The examples below were picked to show each case, not at random.",
                 fontsize=11, y=0.995)
    _legend(fig)
    plt.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.subplots_adjust(hspace=0.16, wspace=0.06)    # gap between rows so the bottom of each image shows
    plt.savefig(path, dpi=170)
    plt.close(fig)


def plot_method_grid(by_img, rows, tag, path, cache_dir=CACHE_DIR, n=4):
    """All four options side by side on the images where they disagree the most
    (some right and some wrong first, then the biggest IoU spread)."""
    def interest(r):
        c = list(r["correct"].values())
        return (any(c) and not all(c), max(r["iou"].values()) - min(r["iou"].values()))
    chosen = sorted(rows, key=interest, reverse=True)[:n]
    if not chosen:
        return
    names = list(PREPROCESS)
    fig, axes = plt.subplots(len(names), len(chosen), squeeze=False,
                             figsize=(max(3.3 * len(chosen), 10.5), 5.0 * len(names) + 1.2))
    for c, r in enumerate(chosen):
        for k, name in enumerate(names):
            _render_panel(axes[k, c], by_img[r["name"]][name], cache_dir)
            if c == 0:
                axes[k, 0].set_ylabel(STAGE_LABEL[name], fontsize=11)
        axes[0, c].set_title(f"true letter: {by_img[r['name']]['none']['label']}",
                             fontsize=11, fontweight="bold")
    fig.suptitle(f"All options on {tag}: the images where they disagree the most", fontsize=12, y=0.995)
    _legend(fig)
    plt.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.subplots_adjust(hspace=0.16, wspace=0.06)    # gap between rows so the bottom of each image shows
    plt.savefig(path, dpi=170)
    plt.close(fig)


def draw_story_figures(tag, records, out_dir, cache_dir=CACHE_DIR, per_cat=1):
    """The four figures for one degradation, drawn from saved records (no MediaPipe needed)."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _slug(tag)
    by_img = _by_image(records)
    rows = _rows(by_img)
    if not rows:
        print(f"    nothing to draw for {tag}")
        return
    for method in STAGES:
        plot_method_story(by_img, rows, tag, method,
                          out_dir / f"story_{slug}_{method.replace('+', '_')}.png", cache_dir, per_cat)
    plot_method_grid(by_img, rows, tag, out_dir / f"story_{slug}_all_methods.png", cache_dir)


def make_story_figures(samples, degrade, tag, out_dir, model, per_cat=1):
    """Compute once, save to the cache, draw the figures. `degrade` maps a BGR image to its
    degraded version (use `lambda img: img` for images that are already degraded). `model` is
    the trained classifier (anything with predict)."""
    print(f"\n  story figures for: {tag}")
    records = collect_story_data(samples, degrade, tag, model)
    save_story_records(tag, records)
    draw_story_figures(tag, records, out_dir, per_cat=per_cat)


def redraw_story_figures(out_dir=None, per_cat=1, tags=None, cache_dir=CACHE_DIR):
    """Redraw the story figures from the cache without running MediaPipe, the classifier,
    CLAHE or Otsu. tags: list of set names to redraw (default: all in the cache)."""
    out_dir = pathlib.Path(out_dir) if out_dir else RUN_DIR / "stories"
    cache = load_story_cache(cache_dir)
    if not cache:
        print(f"No cache found in {pathlib.Path(cache_dir).resolve()}. Run evaluate.py first.")
        return
    for tag, records in cache.items():
        if tags is None or tag in tags:
            print(f"  redrawing: {tag}")
            draw_story_figures(tag, records, out_dir, cache_dir, per_cat)

# ============================================================
# CLAHE SETTINGS SWEEP
# ============================================================
def sweep_clahe_params(samples, model=None, stride=1):
    """Try every setting in CLAHE_GRID on every condition in CLAHE_SWEEP_CONDITIONS.
    results[(family, level)] = {"none": summary, "configs": {(clip, tile, blend): summary}}.
    Each summary also has "correct": per-image right/wrong, so images can be paired with the
    no-preprocessing run. One degraded image is held in memory at a time."""
    samples = samples[::stride]
    configs = [(c, t, b) for c in CLAHE_GRID["clip"] for t in CLAHE_GRID["tile"] for b in CLAHE_GRID["blend"]]
    results = {}
    for fam, lvl in CLAHE_SWEEP_CONDITIONS:
        fn = DEGRADATIONS[fam][0]
        base_runs, runs = [], {cfg: [] for cfg in configs}
        for s in samples:
            deg = fn(s.img, lvl)
            base_runs.append(score_image(deg, s, model))
            for cfg in configs:
                runs[cfg].append(score_image(clahe_with(deg, *cfg), s, model))
        res = {"none": summarize_runs(base_runs),
               "configs": {cfg: summarize_runs(r) for cfg, r in runs.items()}}
        res["none"]["correct"] = [x[2] for x in base_runs]
        for cfg, r in runs.items():
            res["configs"][cfg]["correct"] = [x[2] for x in r]
        results[(fam, lvl)] = res
        best = max(res["configs"].values(), key=lambda v: v["acc"])
        print(f"  {fam} {lvl}: no preprocessing {res['none']['acc']:.0%} accuracy, "
              f"best CLAHE setting {best['acc']:.0%}  ({len(samples)} images, {len(configs)} settings)")
    return results


def best_clahe(results):
    """The setting with the highest mean accuracy over ALL conditions (the lit photos included,
    so a setting that hurts normal photos cannot win). Returns (clip, tile, blend)."""
    cfgs = list(next(iter(results.values()))["configs"])
    return max(cfgs, key=lambda c: np.mean([r["configs"][c]["acc"] for r in results.values()]))


def print_clahe_sweep(results):
    default = (CLAHE_SETTINGS["clip"], CLAHE_SETTINGS["tile"], CLAHE_SETTINGS["blend"])
    for (fam, lvl), r in results.items():
        base = r["none"]
        print(f"\n[{fam} {lvl}]  {base['n']} images.  No preprocessing: detected {base['det']:.0%}, "
              f"accuracy {base['acc']:.0%}, IoU {base['iou']:.2f}")
        print(f"{'clip':>6s} {'tile':>5s} {'blend':>6s} {'detect':>8s} {'accuracy':>9s} {'vs none':>8s} {'IoU':>6s}   wrong->right / right->wrong")
        ranked = sorted(r["configs"].items(), key=lambda kv: (-kv[1]["acc"], -kv[1]["det"]))
        for cfg, v in ranked:
            up = sum(1 for b, c in zip(base["correct"], v["correct"]) if not b and c)
            down = sum(1 for b, c in zip(base["correct"], v["correct"]) if b and not c)
            mark = "   <- current CLAHE_SETTINGS" if cfg == default else ""
            print(f"{cfg[0]:6.1f} {cfg[1]:5d} {cfg[2]:6.1f} {v['det']:8.0%} {v['acc']:9.0%} "
                  f"{(v['acc'] - base['acc']) * 100:+7.0f}p {v['iou']:6.2f}   +{up} / -{down}{mark}")
    best = best_clahe(results)
    mean_best = np.mean([r["configs"][best]["acc"] for r in results.values()])
    mean_none = np.mean([r["none"]["acc"] for r in results.values()])
    n_cfg = len(next(iter(results.values()))["configs"])
    print(f"\nMean accuracy over the {len(results)} conditions: no preprocessing {mean_none:.0%}, "
          f"best CLAHE setting {mean_best:.0%} (clip {best[0]}, tile {best[1]}x{best[1]}, blend {best[2]}).")
    print(f"That is the best of {n_cfg} settings chosen on these same images, so it is optimistic. "
          f"Set CLAHE_SETTINGS to it and confirm on the test set before claiming a gain.")


def plot_clahe_sweep(results, out_dir, metric="acc"):
    """Heat maps of (CLAHE minus no preprocessing) in percentage points, one row per condition and
    one column per blend. Green = CLAHE better, red = worse. metric: "acc" or "det"."""
    word = {"acc": "accuracy", "det": "hand detection"}[metric]
    clips, tiles, blends = CLAHE_GRID["clip"], CLAHE_GRID["tile"], CLAHE_GRID["blend"]
    conds = list(results)
    lim = max(0.05, max(abs(results[c]["configs"][cfg][metric] - results[c]["none"][metric])
                        for c in conds for cfg in results[c]["configs"]))
    fig, axes = plt.subplots(len(conds), len(blends), squeeze=False, layout="constrained",
                             figsize=(4.4 * len(blends) + 1.5, 3.2 * len(conds)))
    for r, cond in enumerate(conds):
        base = results[cond]["none"]
        for c, blend in enumerate(blends):
            M = np.array([[results[cond]["configs"][(clip, tile, blend)][metric] - base[metric]
                           for tile in tiles] for clip in clips])
            ax = axes[r, c]
            im = ax.imshow(M, cmap="RdYlGn", vmin=-lim, vmax=lim)
            ax.set_xticks(range(len(tiles)))
            ax.set_xticklabels([f"{t}x{t}" for t in tiles])
            ax.set_yticks(range(len(clips)))
            ax.set_yticklabels(clips)
            for i in range(len(clips)):
                for j in range(len(tiles)):
                    ax.text(j, i, f"{M[i, j] * 100:+.0f}", ha="center", va="center", fontsize=9)
            ax.set_title(f"{cond[0]} {cond[1]}  (no CLAHE: {base[metric]:.0%})   blend {blend}", fontsize=9)
            if c == 0:
                ax.set_ylabel("clip limit")
            if r == len(conds) - 1:
                ax.set_xlabel("tiles per side")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7,
                        label=f"change in {word} vs no preprocessing (percentage points)")
    cbar.ax.yaxis.set_major_formatter(lambda x, pos: f"{x * 100:+.0f}")
    fig.suptitle(f"CLAHE settings: change in {word} (validation images)", fontsize=12)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / f"clahe_sweep_{word.split()[-1]}.png", dpi=170)
    plt.close(fig)


# ============================================================
# MAIN 
# ============================================================

if __name__ == "__main__":
    OUT_DIR.mkdir(exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Classifier: {CLASSIFIER}   (results go to {RUN_DIR})")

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

    if RUN_SWEEP:
        print("\nTraining classifier on well-lit training images...")
        model = train_classifier(train)

        print("\nDegradation sweep (validation set)...")
        results = run_sweep(valid, model, stride=SWEEP_STRIDE)
        print_sweep(results)
        save_pickle(results, CACHE_DIR / "sweep_results.pkl")
        plot_sweep(results, RUN_DIR / "degradation_sweep.png")
        print(f"Saved {RUN_DIR / 'degradation_sweep.png'}")

        sweep_otsu_params(valid, OTSU_SWEEP_AT[0], OTSU_SWEEP_AT[1], model, stride=SWEEP_STRIDE)

    if RUN_CLAHE_SWEEP:
        if "model" not in globals():
            print("\nTraining classifier on well-lit training images...")
            model = train_classifier(train)
        print("\nCLAHE settings sweep (validation set)...")
        clahe_results = sweep_clahe_params(valid, model, stride=CLAHE_SWEEP_STRIDE)
        save_pickle(clahe_results, CACHE_DIR / "clahe_sweep.pkl")
        print_clahe_sweep(clahe_results)
        plot_clahe_sweep(clahe_results, RUN_DIR, "acc")
        plot_clahe_sweep(clahe_results, RUN_DIR, "det")
        print(f"Saved the CLAHE sweep figures to {RUN_DIR}")

    if RUN_STORIES:
        if "model" not in globals():          # the sweeps already trained it when RUN_SWEEP is on
            print("\nTraining classifier on well-lit training images...")
            model = train_classifier(train)
        print("\nStory figures (test set)...")
        STORY_SETS = [                       # (name for titles and files, images, how to degrade them)
            ("gamma 3.0 dark",           test,     lambda img: gamma_degrade(img, 3.0)),
            ("gamma 0.4 washed out",     test,     lambda img: gamma_degrade(img, 0.4)),
            ("shade 0.6 left shadow",    test,     lambda img: shade_degrade(img, 0.6)),
        ("shade 0.9 wide shadow",    test,     lambda img: shade_degrade(img, 0.9, reach=3.0)),  
            ("pipeline degradation",     degraded, lambda img: img),   # Data/test_degredation is already degraded
        ]
        for tag, imgs, fn in STORY_SETS:
            make_story_figures(imgs, fn, tag, RUN_DIR / "stories", model, per_cat=STORY_PER_CAT)