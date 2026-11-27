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
# CLASSIFIER (kNN for now)
# ============================================================
def make_classifier():
    """Anything with fit(X, y) and predict(X) works here."""
    return knn


def train_classifier(train):
    """Fit on landmark features of the well-lit, unprocessed training images."""
    X, y = [], []
    for s in train:
        lms = get_landmarks(s.img)
        if lms is not None:
            X.append(landmarks_to_features(lms, s.img.shape))
            y.append(s.label)
    model = make_classifier()
    model.fit(np.array(X), y)
    print(f"  classifier trained on {len(X)}/{len(train)} images")
    return model


# ============================================================
# DEGRADATION SWEEP
# ============================================================
def gamma_degrade(img, gamma):
    """gamma > 1 darkens, gamma < 1 washes the image out, gamma = 1 does nothing."""
    return (255 * (img / 255.0) ** gamma).astype(np.uint8)


def shade_degrade(img, strength):
    """Darkens the left edge by `strength` (0-1), fading to no change at the right edge."""
    ramp = np.linspace(1 - strength, 1, img.shape[1])[None, :, None]
    return (img * ramp).astype(np.uint8)


DEGRADATIONS = {                       # family: (function, intensity levels)
    "gamma": (gamma_degrade, [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0]),
    "shade": (shade_degrade, [0.0, 0.2, 0.4, 0.6, 0.8]),
}
NEUTRAL = {"gamma": 1.0, "shade": 0.0}  # the level that leaves the image unchanged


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

    if RUN_SWEEP:
        print("\nTraining classifier on well-lit training images...")
        model = train_classifier(train)

        print("\nDegradation sweep (validation set)...")
        results = run_sweep(valid, model, stride=SWEEP_STRIDE)
        print_sweep(results)
        plot_sweep(results, OUT_DIR / "degradation_sweep.png")
        print(f"Saved {OUT_DIR / 'degradation_sweep.png'}")

        sweep_otsu_params(valid, OTSU_SWEEP_AT[0], OTSU_SWEEP_AT[1], model, stride=SWEEP_STRIDE)