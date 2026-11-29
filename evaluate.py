"""
evaluate.py: do CLAHE, Otsu masking and CLAHE + Otsu help MediaPipe + a classifier read ASL letters in bad light?

Per image: degrade -> preprocess (none / clahe / otsu / clahe+otsu) -> MediaPipe landmarks -> classifier -> letter.
A run goes: train -> CLAHE settings sweep (validation) -> pick the best -> degradation sweep (validation)
            -> final comparison (TEST set, CLAHE frozen) -> story figures.
Everything the figures need is saved in results/<classifier>/cache, so redraw_figures.py can redraw
them without rerunning MediaPipe.
"""
import math
import pathlib
import pickle
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from hand import get_landmarks                              # MediaPipe wrapper
from kNN import landmarks_to_features, knn                  # Ryan's feature function and kNN pipeline
from Preprocessing_Methods import apply_otsu, apply_clahe   # Andres functions :)

# ============================================================
# CONFIG
# ============================================================
DATA = pathlib.Path("Data")
TRAIN_DIR, VALID_DIR, TEST_DIR = DATA / "train", DATA / "valid", DATA / "test"
DEGRADED_DIR = DATA / "test_degredation"       # the pipeline-degraded copies of the test images
OUT_DIR = pathlib.Path("results")
SEED = 12

CLASSIFIER = "svm"                             # "svm" or "knn"
SVM_PARAMS = {"C": 100, "gamma": 0.001, "kernel": "rbf"}   # best from the grid search in classifier.py
RUN_DIR = OUT_DIR / CLASSIFIER                 # figures and cache for this classifier (svm and knn never overwrite each other)
CACHE_DIR = RUN_DIR / "cache"                  # saved results and key images, so figures can be redrawn
TRAIN_FEATS = OUT_DIR / "train_feats.npz"      # training-image landmark features, saved once and shared by both classifiers

CLAHE_SETTINGS = dict(clip=2.0, tile=8, blend=1.0)   # clip limit, tiles per side, blend (1 = full CLAHE, 0.5 = half mixed with the original)
CLAHE_AUTO = True                                    # use the CLAHE sweep's best setting for everything after it (and in later runs, from the saved sweep)
RUN_CLAHE_SWEEP = True                               # try many CLAHE settings on the validation set (slow)
CLAHE_SWEEP_STRIDE = 3                               # 3 = every third validation image
CLAHE_GRID = dict(clip=[0.5, 1.0, 2.0, 4.0], tile=[2, 4, 8], blend=[0.5, 1.0])
CLAHE_SWEEP_CONDITIONS = [("gamma", 1.0), ("gamma", 2.0), ("gamma", 3.0), ("shade_wide", 0.9)]

RUN_SWEEP = True                               # degradation sweep on the validation set
SWEEP_STRIDE = 2                               # 2 = every other validation image

RUN_FINAL = True                               # the numbers to report: TEST set, CLAHE frozen
FINAL_CONDITIONS = [("gamma", 1.0), ("gamma", 2.0), ("gamma", 3.0), ("shade", 0.9), ("shade_wide", 0.7), ("shade_wide", 0.9)]  # plus the pipeline images
PRIMARY_CONDITION = "shade_wide 0.9"           # the one test planned in advance: CLAHE helps when a strong shadow covers the hand
SHADOW_RATIO = 0.5                             # the hand is "in shadow" when it keeps less than this fraction of its brightness

RUN_STORIES = True                             # example figures (test set)
STORY_PER_CAT = 1                              # examples per category in each story figure
CACHE_MAX_SIDE = 640                           # longest side (pixels) of the saved copies of the images

# ============================================================
# DATA
# ============================================================
@dataclass
class Sample:
    name: str                  # file stem, used to match images across folders
    img: np.ndarray            # BGR image
    label: str                 # ground-truth letter
    box: tuple | None          # ground-truth hand box (x1, y1, x2, y2), or None


def load_split(img_dir, label_dir=None):
    """Every jpg in img_dir as a Sample. Letter and hand box come from the Pascal VOC XML with the
    same name (or the same short name, e.g. 'A22') in label_dir (default: img_dir)."""
    img_dir = pathlib.Path(img_dir)
    label_dir = pathlib.Path(label_dir or img_dir)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Folder not found: {img_dir.resolve()}")
    samples, missing = [], 0
    for p in sorted(q for q in img_dir.iterdir() if q.suffix.lower() in (".jpg", ".jpeg")):
        img = cv2.imread(str(p))
        if img is None:
            print(f"  could not read {p.name}, skipping")
            continue
        xml = next((x for x in (label_dir / f"{st}.xml" for st in (p.stem, p.stem.split("_")[0])) if x.exists()), None)
        if xml:
            obj = ET.parse(xml).getroot().find("object")
            b = obj.find("bndbox")
            label = obj.find("name").text
            box = tuple(int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
        else:
            label, box, missing = p.name[0].upper(), None, missing + 1
        samples.append(Sample(p.stem, img, label, box))
    if missing:
        print(f"  warning: {missing}/{len(samples)} images in {img_dir} had no XML (no box)")
    return samples


def check_data(splits, degraded):
    """Print what each split holds, and flag photos shared between train/valid and test (that would inflate accuracy)."""
    for title, samples in splits.items():
        print(f"\n{title}: {len(samples)} images, {sum(s.box is not None for s in samples)} with boxes, "
              f"{len({s.img.shape[:2] for s in samples})} distinct sizes")
        print("  letters:", dict(sorted(Counter(s.label for s in samples).items())))
    key = lambda ss: {s.name.split("_")[0] for s in ss}
    for name in ("train", "valid"):
        shared = key(splits[name]) & key(splits["test"])
        print(f"  WARNING: {len(shared)} names appear in both {name} and test: {sorted(shared)[:5]}" if shared
              else f"  no shared names between {name} and test")
    print("  degraded set matches test set filenames:", {s.name for s in splits["test"]} == {s.name for s in degraded})

# ============================================================
# PREPROCESSING: CLAHE, Otsu hand isolation, and both
# ============================================================
def clahe_with(img, clip=2.0, tile=8, blend=1.0):
    """CLAHE (Andres' apply_clahe) with tile x tile tiles; blend 0.5 mixes it half-and-half with the original."""
    out = apply_clahe(img, clip, (tile, tile))
    return out if blend >= 1.0 else cv2.addWeighted(out, blend, img, 1.0 - blend, 0)


def isolate_hand(img):
    """Otsu hand isolation -> (image with the background blacked out, hand box or None).
    Blur, Otsu threshold (apply_otsu), open/close, keep the largest region. Otsu doesn't say which side
    is the hand, so both are tried and the one whose region touches the image border least wins
    (no ground truth is used)."""
    h, w = img.shape[:2]
    binary = apply_otsu(cv2.GaussianBlur(img, (5, 5), 0))
    k = max(3, int(0.01 * min(h, w)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    best = None
    for polarity in (binary, 255 - binary):
        m = cv2.morphologyEx(cv2.morphologyEx(polarity, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] < 0.02 * h * w:          # ignore regions under 2% of the image
            continue
        comp = labels == i
        border = comp[0].sum() + comp[-1].sum() + comp[:, 0].sum() + comp[:, -1].sum()
        if best is None or border < best[0]:
            best = (border, comp, stats[i])
    if best is None:
        return np.zeros_like(img), None
    _, comp, st = best
    x, y, bw, bh = (int(v) for v in st[:4])
    return np.where(comp[..., None], img, 0).astype(np.uint8), (x, y, x + bw, y + bh)


PREPROCESS = {                                  # each maps a BGR image to the image MediaPipe will see
    "none":       lambda img: img,
    "clahe":      lambda img: clahe_with(img, **CLAHE_SETTINGS),
    "otsu":       lambda img: isolate_hand(img)[0],
    "clahe+otsu": lambda img: isolate_hand(clahe_with(img, **CLAHE_SETTINGS))[0],
}

# ============================================================
# CLASSIFIER
# ============================================================
def train_classifier(train):
    """Fit the chosen classifier on the well-lit, unprocessed training images. MediaPipe is the slow part, so the
    landmark features are saved once and reused. Delete results/train_feats.npz if landmarks_to_features changes."""
    names = np.array([s.name for s in train])
    if TRAIN_FEATS.exists() and np.array_equal(np.load(TRAIN_FEATS)["names"], names):
        d = np.load(TRAIN_FEATS)
        X, y = d["X"], d["y"]
        print(f"  using saved training features from {TRAIN_FEATS}")
    else:
        X, y = [], []
        for s in train:
            lms = get_landmarks(s.img)
            if lms is not None:
                X.append(landmarks_to_features(lms, s.img.shape))
                y.append(s.label)
        X, y = np.array(X), np.array(y)
        TRAIN_FEATS.parent.mkdir(parents=True, exist_ok=True)
        np.savez(TRAIN_FEATS, X=X, y=y, names=names)
        print(f"  landmarks found in {len(X)}/{len(train)} training images, saved to {TRAIN_FEATS}")
    if CLASSIFIER not in ("svm", "knn"):
        raise ValueError(f'CLASSIFIER must be "svm" or "knn", not {CLASSIFIER!r}')
    model = make_pipeline(StandardScaler(), SVC(**SVM_PARAMS)) if CLASSIFIER == "svm" else clone(knn)
    model.fit(X, y)
    print(f"  {CLASSIFIER} trained on {len(X)}/{len(train)} images")
    return model

# ============================================================
# MEASURING: one image, one condition, statistics
# ============================================================
def box_iou(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    union = area(a) + area(b) - ix * iy
    return ix * iy / union if union else 0.0


def landmark_box(lms, shape):
    """Pixel box around MediaPipe's 21 landmarks, clipped to the image."""
    h, w = shape[:2]
    xs, ys = [p.x * w for p in lms], [p.y * h for p in lms]
    return (int(max(0, min(xs))), int(max(0, min(ys))), int(min(w - 1, max(xs))), int(min(h - 1, max(ys))))


def read_hand(proc, s, model):
    """MediaPipe + classifier on one processed image. No hand found = IoU 0 and wrong."""
    lms = get_landmarks(proc)
    if lms is None:
        return dict(det=False, iou=0.0, pred=None, ok=False, lms=None, box=None)
    box = landmark_box(lms, proc.shape)
    pred = str(model.predict([landmarks_to_features(lms, proc.shape)])[0])
    return dict(det=True, iou=box_iou(box, s.box) if s.box else 0.0, pred=pred, ok=pred == s.label,
                lms=[(p.x, p.y, p.z) for p in lms], box=box)


def hand_kept(original, degraded, box):
    """Fraction of its brightness the hand kept: mean gray inside the dataset box after degrading / before."""
    if box is None:
        return float("nan")
    h, w = original.shape[:2]
    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x2 <= x1 or y2 <= y1:
        return float("nan")
    gray = lambda im: cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).mean()
    return float(gray(degraded) / max(gray(original), 1e-6))


def evaluate(samples, degrade, methods, model, originals=None):
    """Degrade each image once, run every method on it. Returns ({method: {"det", "iou", "ok"} arrays}, hand_kept array).
    methods: {name: image -> image}. originals: {name: undegraded image}, only for already-degraded samples."""
    out = {m: {"det": [], "iou": [], "ok": []} for m in methods}
    kept = []
    for s in samples:
        deg = degrade(s.img)
        kept.append(hand_kept(originals[s.name] if originals else s.img, deg, s.box))
        for m, fn in methods.items():
            r = read_hand(fn(deg), s, model)
            for k in out[m]:
                out[m][k].append(r[k])
    return {m: {k: np.array(v) for k, v in d.items()} for m, d in out.items()}, np.array(kept)


def wilson(k, n, z=1.96):
    """95% interval for a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - half, c + half


def mcnemar(a, b):
    """Exact McNemar test on paired right/wrong arrays: (wrong->right, right->wrong, p)."""
    up, down = int((~a & b).sum()), int((a & ~b).sum())
    n = up + down
    if n == 0:
        return up, down, 1.0
    return up, down, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(up, down) + 1)) / 2 ** n)


def save_pickle(obj, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path):
    """None if the file does not exist."""
    path = pathlib.Path(path)
    return pickle.load(open(path, "rb")) if path.exists() else None

# ============================================================
# DEGRADATIONS AND THE DEGRADATION SWEEP
# ============================================================
def gamma_degrade(img, gamma):
    """gamma > 1 darkens, gamma < 1 washes out, 1 does nothing."""
    return (255 * (img / 255.0) ** gamma).astype(np.uint8)


def shade_degrade(img, strength, reach=1.0):
    """Darkens the left edge by `strength` (0-1), fading to nothing at the right edge. reach > 1 pushes the
    shadow across the image onto the hand (strength 0.9, reach 3 leaves the middle at about 30% brightness)."""
    x = np.linspace(0, 1, img.shape[1])
    ramp = np.linspace(1 - strength, 1, img.shape[1]) if reach == 1.0 else 1 - strength * (1 - x) ** (1 / reach)
    return (img * ramp[None, :, None]).astype(np.uint8)


DEGRADATIONS = {                               # family: (function, intensity levels)
    "gamma":      (gamma_degrade, [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0]),
    "shade":      (shade_degrade, [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95]),
    "shade_wide": (lambda img, strength: shade_degrade(img, strength, reach=3.0), [0.5, 0.7, 0.9]),
}
NEUTRAL = {"gamma": 1.0, "shade": 0.0, "shade_wide": None}   # the level that leaves the image unchanged


def run_sweep(samples, model, stride=1):
    """results[family][level] = {method: arrays}."""
    samples, results = samples[::stride], {}
    for fam, (fn, levels) in DEGRADATIONS.items():
        results[fam] = {}
        for lvl in levels:
            res, _ = evaluate(samples, lambda img: fn(img, lvl), PREPROCESS, model)
            results[fam][lvl] = res
            print(f"  {fam} {lvl}: detection " + "  ".join(f"{m} {res[m]['det'].mean():.0%}" for m in res))
    return results


def print_sweep(results):
    methods = list(PREPROCESS)
    tables = [("det", "Hand detection rate", "{:>11.0%}"),
              ("iou", "Mean IoU (MediaPipe box vs dataset box; missed hand = 0)", "{:>11.2f}"),
              ("ok", "Gesture accuracy (missed hand = wrong)", "{:>11.0%}")]
    for fam, levels in results.items():
        for key, title, fmt in tables:
            print(f"\n[{fam}] {title}")
            print(f"{'level':>9s}" + "".join(f"{m:>12s}" for m in methods))
            for lvl, res in levels.items():
                tag = " (none)" if lvl == NEUTRAL[fam] else ""
                print(f"{str(lvl) + tag:>9s}" + "".join(" " + fmt.format(res[m][key].mean()) for m in methods))
        print(f"\n[{fam}] Images rescued / lost vs no preprocessing (detection)")
        print(f"{'level':>9s}" + "".join(f"{m:>12s}" for m in methods[1:]))
        for lvl, res in levels.items():
            b = res["none"]["det"]
            print(f"{str(lvl):>9s}" + "".join(f"{'+%d/-%d' % ((~b & res[m]['det']).sum(), (b & ~res[m]['det']).sum()):>12s}"
                                              for m in methods[1:]))


def plot_sweep(results, path):
    colors = {"none": "#555555", "clahe": "#2a7fbf", "otsu": "#d9694a", "clahe+otsu": "#8e5ab8"}
    metrics = [("det", "Hand detection rate", True), ("iou", "Mean IoU", False), ("ok", "Gesture accuracy", True)]
    fig, axes = plt.subplots(len(results), 3, figsize=(15, 3.8 * len(results)), squeeze=False)
    for r, (fam, levels) in enumerate(results.items()):
        xs = np.arange(len(levels))
        for c, (key, title, band) in enumerate(metrics):
            ax = axes[r, c]
            for m in PREPROCESS:
                ax.plot(xs, [res[m][key].mean() for res in levels.values()], marker="o", color=colors[m], label=m)
                if band:
                    ci = np.array([wilson(res[m][key].sum(), len(res[m][key])) for res in levels.values()])
                    ax.fill_between(xs, ci[:, 0], ci[:, 1], color=colors[m], alpha=0.10)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{l}\n(none)" if l == NEUTRAL[fam] else str(l) for l in levels], fontsize=8)
            ax.set_ylim(0, 1)
            ax.set_title(f"{title}  [{fam}]", fontsize=10)
            ax.set_xlabel("gamma (<1 brighter, >1 darker)" if fam == "gamma" else "shadow strength on the left side")
            ax.grid(alpha=0.3)
            if r == 0 and c == 0:
                ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)

# ============================================================
# CLAHE SETTINGS SWEEP
# ============================================================
def sweep_clahe(samples, model, stride=1):
    """results[(family, level)] = {"none": arrays, (clip, tile, blend): arrays, ...} on the validation images."""
    cfgs = [(c, t, b) for c in CLAHE_GRID["clip"] for t in CLAHE_GRID["tile"] for b in CLAHE_GRID["blend"]]
    methods = {"none": lambda img: img, **{cfg: (lambda img, cfg=cfg: clahe_with(img, *cfg)) for cfg in cfgs}}
    results = {}
    for fam, lvl in CLAHE_SWEEP_CONDITIONS:
        res, _ = evaluate(samples[::stride], lambda img: DEGRADATIONS[fam][0](img, lvl), methods, model)
        results[(fam, lvl)] = res
        best = max(res[c]["ok"].mean() for c in cfgs)
        print(f"  {fam} {lvl}: no preprocessing {res['none']['ok'].mean():.0%} accuracy, best CLAHE setting {best:.0%}  "
              f"({len(res['none']['ok'])} images, {len(cfgs)} settings)")
    return results


def best_clahe(results):
    """Setting with the highest mean accuracy over ALL conditions (the lit photos too, so one that hurts normal photos can't win)."""
    cfgs = [k for k in next(iter(results.values())) if k != "none"]
    return max(cfgs, key=lambda c: np.mean([res[c]["ok"].mean() for res in results.values()]))


def print_clahe_sweep(results):
    cur = (CLAHE_SETTINGS["clip"], CLAHE_SETTINGS["tile"], CLAHE_SETTINGS["blend"])
    for (fam, lvl), res in results.items():
        b = res["none"]
        print(f"\n[{fam} {lvl}]  {len(b['ok'])} images.  No preprocessing: detected {b['det'].mean():.0%}, "
              f"accuracy {b['ok'].mean():.0%}, IoU {b['iou'].mean():.2f}")
        print(f"{'clip':>6s} {'tile':>5s} {'blend':>6s} {'detect':>8s} {'accuracy':>9s} {'vs none':>8s} {'IoU':>6s}   wrong->right / right->wrong")
        for cfg in sorted((k for k in res if k != "none"), key=lambda k: (-res[k]["ok"].mean(), -res[k]["det"].mean())):
            v = res[cfg]
            print(f"{cfg[0]:6.1f} {cfg[1]:5d} {cfg[2]:6.1f} {v['det'].mean():8.0%} {v['ok'].mean():9.0%} "
                  f"{(v['ok'].mean() - b['ok'].mean()) * 100:+7.0f}p {v['iou'].mean():6.2f}   "
                  f"+{(~b['ok'] & v['ok']).sum()} / -{(b['ok'] & ~v['ok']).sum()}{'   <- current CLAHE_SETTINGS' if cfg == cur else ''}")
    best = best_clahe(results)
    print(f"\nMean accuracy over the {len(results)} conditions: no preprocessing "
          f"{np.mean([r['none']['ok'].mean() for r in results.values()]):.0%}, best CLAHE setting "
          f"{np.mean([r[best]['ok'].mean() for r in results.values()]):.0%} (clip {best[0]}, tile {best[1]}x{best[1]}, blend {best[2]}).")
    print(f"That is the best of {len(next(iter(results.values()))) - 1} settings chosen on these same images, so it is optimistic. "
          f"Confirm it on the test set before claiming a gain.")


def plot_clahe_sweep(results, out_dir, metric="ok"):
    """Heat maps of (CLAHE minus no preprocessing) in percentage points; green = better, red = worse. metric: "ok" or "det"."""
    word = {"ok": "accuracy", "det": "hand detection"}[metric]
    clips, tiles, blends = CLAHE_GRID["clip"], CLAHE_GRID["tile"], CLAHE_GRID["blend"]
    delta = lambda res, cfg: res[cfg][metric].mean() - res["none"][metric].mean()
    lim = max(0.05, max(abs(delta(res, k)) for res in results.values() for k in res if k != "none"))
    fig, axes = plt.subplots(len(results), len(blends), squeeze=False, layout="constrained",
                             figsize=(4.4 * len(blends) + 1.5, 3.2 * len(results)))
    for r, (cond, res) in enumerate(results.items()):
        for c, blend in enumerate(blends):
            M = np.array([[delta(res, (clip, tile, blend)) for tile in tiles] for clip in clips])
            ax = axes[r, c]
            im = ax.imshow(M, cmap="RdYlGn", vmin=-lim, vmax=lim)
            ax.set_xticks(range(len(tiles)))
            ax.set_xticklabels([f"{t}x{t}" for t in tiles])
            ax.set_yticks(range(len(clips)))
            ax.set_yticklabels(clips)
            for i in range(len(clips)):
                for j in range(len(tiles)):
                    ax.text(j, i, f"{M[i, j] * 100:+.0f}", ha="center", va="center", fontsize=9)
            ax.set_title(f"{cond[0]} {cond[1]}  (no CLAHE: {res['none'][metric].mean():.0%})   blend {blend}", fontsize=9)
            if c == 0:
                ax.set_ylabel("clip limit")
            if r == len(results) - 1:
                ax.set_xlabel("tiles per side")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label=f"change in {word} vs no preprocessing (percentage points)")
    cbar.ax.yaxis.set_major_formatter(lambda x, pos: f"{x * 100:+.0f}")
    fig.suptitle(f"CLAHE settings: change in {word} (validation images)", fontsize=12)
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    plt.savefig(pathlib.Path(out_dir) / f"clahe_sweep_{word.split()[-1]}.png", dpi=170)
    plt.close(fig)

# ============================================================
# FINAL COMPARISON
# ============================================================
def final_comparison(conditions, model):
    """conditions: [(label, samples, degrade, originals or None)]. results[label] = {"res": arrays per method, "kept": hand brightness kept}."""
    results = {}
    for label, samples, degrade, originals in conditions:
        res, kept = evaluate(samples, degrade, PREPROCESS, model, originals)
        results[label] = dict(res=res, kept=kept)
        print(f"  {label} ({len(samples)} images): " + "   ".join(f"{m} {res[m]['ok'].mean():.0%}" for m in res))
    return results


def print_final(results, clahe):
    print(f"\nFINAL COMPARISON on the test set. CLAHE: clip {clahe['clip']}, tile {clahe['tile']}x{clahe['tile']}, "
          f"blend {clahe['blend']}. Classifier: {CLASSIFIER}.")
    for label, r in results.items():
        base, n = r["res"]["none"], len(r["res"]["none"]["ok"])
        print(f"\n[{label}]  {n} images{'   <-- PRIMARY test' if label == PRIMARY_CONDITION else ''}")
        print(f"{'method':>11s} {'detect':>7s} {'p(detect)':>10s} {'accuracy':>9s} {'95% interval':>14s} {'vs none':>8s}"
              f" {'wrong->right / right->wrong':>29s} {'p(acc)':>7s} {'IoU':>5s}")
        for m, v in r["res"].items():
            lo, hi = wilson(v["ok"].sum(), n)
            if m == "none":
                diff = moves = p = pd = "-"
            else:
                up, down, pa = mcnemar(base["ok"], v["ok"])
                diff, moves, p, pd = f"{(v['ok'].mean() - base['ok'].mean()) * 100:+.0f}p", f"+{up} / -{down}", f"{pa:.3f}", f"{mcnemar(base['det'], v['det'])[2]:.3f}"
            print(f"{m:>11s} {v['det'].mean():7.0%} {pd:>10s} {v['ok'].mean():9.0%} {f'[{lo:.0%}, {hi:.0%}]':>14s} {diff:>8s}"
                  f" {moves:>29s} {p:>7s} {v['iou'].mean():5.2f}")
    print("\np = exact McNemar test against no preprocessing on the same images (small = a real difference, not luck).")
    print("Only the PRIMARY test was planned in advance. The rest are exploratory: about 20 comparisons on a small set,")
    print("so treat p between 0.01 and 0.1 as suggestive at most.")


def print_primary(results):
    """The test planned in advance: does CLAHE find the hand more often when a strong shadow covers it?"""
    r = results.get(PRIMARY_CONDITION)
    if not r:
        return
    b, c = r["res"]["none"], r["res"]["clahe"]
    ud, dd, pd = mcnemar(b["det"], c["det"])
    ua, da, pa = mcnemar(b["ok"], c["ok"])
    print(f"\nPRIMARY RESULT ({PRIMARY_CONDITION}, {len(b['ok'])} test images, CLAHE vs no preprocessing):")
    print(f"  hand detected:  {b['det'].mean():.0%} -> {c['det'].mean():.0%}   (+{ud} found / -{dd} lost, McNemar p = {pd:.3f})")
    print(f"  letter correct: {b['ok'].mean():.0%} -> {c['ok'].mean():.0%}   (+{ua} / -{da}, McNemar p = {pa:.3f})")
    print("  Report this exactly as it comes out, whichever way it goes.")


def print_shadow_analysis(results):
    """For the shadow conditions: did the shadow actually land on the hand? Compare methods inside each group."""
    print(f"\nDID THE SHADOW COVER THE HAND?  'In shadow' = the hand kept less than {SHADOW_RATIO:.0%} of its brightness.")
    print("Each group is small, and the same photos appear in several conditions, so do not add the tables together.")
    for label, r in results.items():
        if not label.startswith(("shade", "pipeline")):
            continue
        for name, idx in ((f"hand in shadow (kept < {SHADOW_RATIO:.0%})", np.where(r["kept"] < SHADOW_RATIO)[0]),
                          (f"hand mostly lit (kept >= {SHADOW_RATIO:.0%})", np.where(r["kept"] >= SHADOW_RATIO)[0])):
            if len(idx) == 0:
                continue
            print(f"\n[{label}]  {name}:  {len(idx)} of {len(r['kept'])} images, hand kept {np.mean(r['kept'][idx]):.0%} of its brightness on average")
            print(f"{'method':>11s} {'detect':>7s} {'p(detect)':>10s} {'accuracy':>9s} {'wrong->right / right->wrong':>29s} {'p(acc)':>7s}")
            base = r["res"]["none"]
            for m, v in r["res"].items():
                if m == "none":
                    moves = p = pd = "-"
                else:
                    up, down, pa = mcnemar(base["ok"][idx], v["ok"][idx])
                    moves, p, pd = f"+{up} / -{down}", f"{pa:.3f}", f"{mcnemar(base['det'][idx], v['det'][idx])[2]:.3f}"
                print(f"{m:>11s} {v['det'][idx].mean():7.0%} {pd:>10s} {v['ok'][idx].mean():9.0%} {moves:>29s} {p:>7s}")


def plot_final(results, path, clahe):
    """Grouped bars per condition: accuracy and hand detection for every method, with 95% intervals."""
    colors = {"none": "#555555", "clahe": "#2a7fbf", "otsu": "#d9694a", "clahe+otsu": "#8e5ab8"}
    labels, methods = list(results), list(PREPROCESS)
    xs, width = np.arange(len(labels)), 0.8 / len(methods)
    fig, axes = plt.subplots(1, 2, figsize=(max(11, 2.2 * len(labels)), 4.8), sharey=True)
    for ax, (key, title) in zip(axes, [("ok", "Gesture accuracy (missed hand = wrong)"), ("det", "Hand detection rate")]):
        for j, m in enumerate(methods):
            vals = np.array([results[l]["res"][m][key].mean() for l in labels])
            ci = np.array([wilson(results[l]["res"][m][key].sum(), len(results[l]["res"][m][key])) for l in labels])
            ax.bar(xs + (j - (len(methods) - 1) / 2) * width, vals, width, yerr=[vals - ci[:, 0], ci[:, 1] - vals],
                   capsize=2, color=colors[m], label=m)
        ax.set_xticks(xs)
        ax.set_xticklabels([l.replace(" ", "\n", 1) for l in labels], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), fontsize=9, frameon=False)
    n = len(results[labels[0]]["res"]["none"]["ok"])
    fig.suptitle(f"Test set, CLAHE frozen at clip {clahe['clip']}, tile {clahe['tile']}x{clahe['tile']}, blend {clahe['blend']}  "
                 f"({CLASSIFIER}, about {n} images per condition, 95% intervals)", fontsize=11)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(path, dpi=200)
    plt.close(fig)

# ============================================================
# STORY FIGURES: before/after boxes for CLAHE, Otsu, CLAHE + Otsu
# ============================================================
# Computed once, saved in CACHE_DIR (story_records.pkl + thumbs/), and drawn from the saved records, so they can be redrawn
# without MediaPipe. A record: set, method, name, label, gt_box, hw, otsu_box, detected, pred, correct, iou, mp_box,
# landmarks (21 x (x, y, z)), thumb. Boxes are in original pixels; thumbnails are smaller.
COLORS = dict(gt=(0, 255, 0), mp=(255, 140, 0), otsu=(255, 40, 40), lm=(0, 220, 255))
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
STAGES = {"clahe": ["none", "clahe"], "otsu": ["none", "otsu"], "clahe+otsu": ["none", "clahe", "clahe+otsu"]}
STAGE_LABEL = {"none": "no preprocessing", "clahe": "after CLAHE", "otsu": "after Otsu\n(background removed)",
               "clahe+otsu": "after CLAHE + Otsu"}
METHOD_TITLE = {"clahe": "CLAHE", "otsu": "Otsu masking", "clahe+otsu": "CLAHE + Otsu"}
CATEGORIES = {"helped": ("wrong -> right", "#2e9e5b"), "hurt": ("right -> wrong", "#d64545"),
              "both right": ("right either way", "#6b7280"), "both wrong": ("wrong either way", "#6b7280")}
VERDICT_COLOR = {"right": "#1f9d55", "wrong": "#d64545", "none": "#4b5563"}


def story_records(samples, degrade, tag, model):
    """Run every PREPROCESS option on every degraded image, save a small JPEG of what MediaPipe saw, return the records."""
    slug = "".join(ch if ch.isalnum() else "_" for ch in tag.lower()).strip("_")
    records = []
    for i, s in enumerate(x for x in samples if x.box is not None):
        deg = degrade(s.img)
        for method in PREPROCESS:
            otsu_box = None
            if method == "otsu":
                proc, otsu_box = isolate_hand(deg)
            elif method == "clahe+otsu":
                proc, otsu_box = isolate_hand(clahe_with(deg, **CLAHE_SETTINGS))
            else:
                proc = PREPROCESS[method](deg)
            r = read_hand(proc, s, model)
            rel = f"thumbs/{slug}/{method.replace('+', '_')}/{s.name}.jpg"
            (CACHE_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
            scale = min(1.0, CACHE_MAX_SIDE / max(proc.shape[:2]))
            small = cv2.resize(proc, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else proc
            cv2.imwrite(str(CACHE_DIR / rel), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
            records.append(dict(set=tag, method=method, name=s.name, label=s.label, gt_box=s.box, hw=s.img.shape[:2],
                                otsu_box=otsu_box, detected=r["det"], pred=r["pred"], correct=r["ok"], iou=r["iou"],
                                mp_box=r["box"], landmarks=r["lms"], thumb=rel))
        if (i + 1) % 20 == 0:
            print(f"    {tag}: {i + 1}/{len(samples)} images")
    return records


def _panel(ax, rec):
    """One saved record: the image MediaPipe saw, dataset box (green), Otsu region (red), landmarks, MediaPipe box (orange), and the letter guessed."""
    vis = cv2.cvtColor(cv2.imread(str(CACHE_DIR / rec["thumb"])), cv2.COLOR_BGR2RGB)
    sh, sw = vis.shape[:2]
    f, t = sw / rec["hw"][1], max(2, sw // 250)

    def box(b, color):           # scale to the thumbnail and keep the lines inside the image
        m = t // 2 + 1
        x1, y1, x2, y2 = (int(v * f) for v in b)
        cv2.rectangle(vis, (min(max(x1, m), sw - 1 - m), min(max(y1, m), sh - 1 - m)),
                      (min(max(x2, m), sw - 1 - m), min(max(y2, m), sh - 1 - m)), color, t)
    if rec["gt_box"]:
        box(rec["gt_box"], COLORS["gt"])
    if rec["otsu_box"]:
        box(rec["otsu_box"], COLORS["otsu"])
    if rec["landmarks"]:
        pts = [(int(x * sw), int(y * sh)) for x, y, _ in rec["landmarks"]]
        for a, b in HAND_EDGES:
            cv2.line(vis, pts[a], pts[b], COLORS["lm"], t)
        for pt in pts:
            cv2.circle(vis, pt, t + 1, (255, 255, 255), -1)
        box(rec["mp_box"], COLORS["mp"])
    verdict = "none" if not rec["detected"] else ("right" if rec["correct"] else "wrong")
    text = "no hand found" if not rec["detected"] else f"predicted: {rec['pred']}  ({verdict})\nIoU {rec['iou']:.2f}"
    ax.imshow(vis)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=10, fontweight="bold", color="white",
            bbox=dict(facecolor=VERDICT_COLOR[verdict], alpha=0.92, pad=3, edgecolor="none"))


def plot_story(by_img, tag, method, path, per_cat=1):
    """Columns = example images (helped / hurt / both right / both wrong), rows = processing stages."""
    rng = np.random.default_rng(SEED)
    cats = {c: [] for c in CATEGORIES}
    for name, d in by_img.items():
        b, m = d["none"], d[method]
        if m["correct"] and not b["correct"]:
            cats["helped"].append((m["iou"] - b["iou"], name))
        elif b["correct"] and not m["correct"]:
            cats["hurt"].append((b["iou"] - m["iou"], name))
        elif b["correct"] and m["correct"]:
            cats["both right"].append((min(b["iou"], m["iou"]), name))
        else:
            cats["both wrong"].append((rng.random(), name))
    picks = [(c, name) for c, items in cats.items() for _, name in sorted(items, key=lambda t: -t[0])[:per_cat]]
    if not picks:
        return
    stages = STAGES[method]
    fig, axes = plt.subplots(len(stages), len(picks), squeeze=False, figsize=(max(3.3 * len(picks), 10.5), 5.0 * len(stages) + 1.5))
    for c, (cat, name) in enumerate(picks):
        for k, stage in enumerate(stages):
            _panel(axes[k, c], by_img[name][stage])
            if c == 0:
                axes[k, 0].set_ylabel(STAGE_LABEL[stage], fontsize=11)
        axes[0, c].set_title(f"{cat.upper()}  ({CATEGORIES[cat][0]})\ntrue letter: {by_img[name]['none']['label']}",
                             color=CATEGORIES[cat][1], fontsize=11, fontweight="bold")
    mean = lambda meth, key: np.mean([d[meth][key] for d in by_img.values()])
    helped = sum(d[method]["correct"] and not d["none"]["correct"] for d in by_img.values())
    hurt = sum(d["none"]["correct"] and not d[method]["correct"] for d in by_img.values())
    fig.suptitle(f"{METHOD_TITLE[method]} on {tag}\nAll {len(by_img)} images: letter guessed correctly {mean('none', 'correct'):.0%} -> "
                 f"{mean(method, 'correct'):.0%}   (helped {helped} images, hurt {hurt})\nHand found {mean('none', 'detected'):.0%} -> "
                 f"{mean(method, 'detected'):.0%}, mean IoU {mean('none', 'iou'):.2f} -> {mean(method, 'iou'):.2f}\n"
                 f"The examples below were picked to show each case, not at random.", fontsize=11, y=0.995)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], color=tuple(v / 255 for v in COLORS[k]), lw=3, label=lab) for k, lab in
                        [("gt", "dataset box"), ("mp", "MediaPipe box"), ("otsu", "region Otsu kept"), ("lm", "hand landmarks")]],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    plt.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.subplots_adjust(hspace=0.16, wspace=0.06)
    plt.savefig(path, dpi=170)
    plt.close(fig)


def draw_story_figures(tag, records, out_dir, per_cat=1):
    """The three figures (CLAHE, Otsu, CLAHE + Otsu) for one degradation, drawn from saved records."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_img = {}
    for r in records:
        by_img.setdefault(r["name"], {})[r["method"]] = r
    by_img = {n: d for n, d in by_img.items() if all(m in d for m in PREPROCESS)}
    slug = "".join(ch if ch.isalnum() else "_" for ch in tag.lower()).strip("_")
    for method in STAGES:
        plot_story(by_img, tag, method, out_dir / f"story_{slug}_{method.replace('+', '_')}.png", per_cat)


def redraw_story_figures(out_dir=None, per_cat=1, tags=None):
    """Redraw from the cache without MediaPipe, the classifier, CLAHE or Otsu."""
    cache = load_pickle(CACHE_DIR / "story_records.pkl") or {}
    if not cache:
        print(f"No cache found in {CACHE_DIR.resolve()}. Run evaluate.py first.")
    for tag, records in cache.items():
        if tags is None or tag in tags:
            print(f"  redrawing: {tag}")
            draw_story_figures(tag, records, out_dir or RUN_DIR / "stories", per_cat)

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Classifier: {CLASSIFIER}   (results go to {RUN_DIR})")

    print("Loading data...")
    train, valid, test = load_split(TRAIN_DIR), load_split(VALID_DIR), load_split(TEST_DIR)
    degraded = load_split(DEGRADED_DIR, label_dir=TEST_DIR)
    check_data({"train": train, "valid": valid, "test": test}, degraded)

    print("\nTraining classifier on well-lit training images...")
    model = train_classifier(train)

    if RUN_CLAHE_SWEEP:
        print("\nCLAHE settings sweep (validation set)...")
        clahe_results = sweep_clahe(valid, model, CLAHE_SWEEP_STRIDE)
        save_pickle(clahe_results, CACHE_DIR / "clahe_sweep.pkl")
        print_clahe_sweep(clahe_results)
        plot_clahe_sweep(clahe_results, RUN_DIR, "ok")
        plot_clahe_sweep(clahe_results, RUN_DIR, "det")
    if CLAHE_AUTO:
        saved = clahe_results if RUN_CLAHE_SWEEP else load_pickle(CACHE_DIR / "clahe_sweep.pkl")
        if saved:
            best = best_clahe(saved)
            CLAHE_SETTINGS.update(clip=best[0], tile=best[1], blend=best[2])
            print(f"\nCLAHE_AUTO: everything below uses clip {best[0]}, tile {best[1]}x{best[1]}, blend {best[2]} (best in the CLAHE sweep).")
            print("  The degradation sweep runs on the same validation images that picked it, so its CLAHE rows are optimistic.")
        else:
            print(f"\nCLAHE_AUTO is on but there is no CLAHE sweep yet, so CLAHE stays {CLAHE_SETTINGS}. Run once with RUN_CLAHE_SWEEP = True.")

    if RUN_SWEEP:
        print("\nDegradation sweep (validation set)...")
        results = run_sweep(valid, model, SWEEP_STRIDE)
        print_sweep(results)
        save_pickle(results, CACHE_DIR / "sweep_results.pkl")
        plot_sweep(results, RUN_DIR / "degradation_sweep.png")

    if RUN_FINAL:
        print(f"\nFinal comparison on the TEST set, CLAHE frozen at {CLAHE_SETTINGS}...")
        conds = [(f"{fam} {lvl}", test, lambda img, f=DEGRADATIONS[fam][0], l=lvl: f(img, l), None) for fam, lvl in FINAL_CONDITIONS]
        conds.append(("pipeline degradation", degraded, lambda img: img, {s.name: s.img for s in test}))
        final = final_comparison(conds, model)
        save_pickle(dict(results=final, clahe=dict(CLAHE_SETTINGS), classifier=CLASSIFIER), CACHE_DIR / "final_results.pkl")
        print_final(final, CLAHE_SETTINGS)
        print_primary(final)
        print_shadow_analysis(final)
        plot_final(final, RUN_DIR / "final_comparison.png", CLAHE_SETTINGS)

    if RUN_STORIES:
        print("\nStory figures (test set)...")
        sets = [("gamma 3.0 dark", test, lambda img: gamma_degrade(img, 3.0)),
                ("gamma 0.4 washed out", test, lambda img: gamma_degrade(img, 0.4)),
                ("shade 0.6 left shadow", test, lambda img: shade_degrade(img, 0.6)),
                ("shade 0.9 wide shadow", test, lambda img: shade_degrade(img, 0.9, reach=3.0)),
                ("pipeline degradation", degraded, lambda img: img)]
        cache = load_pickle(CACHE_DIR / "story_records.pkl") or {}
        for tag, imgs, fn in sets:
            print(f"\n  story figures for: {tag}")
            cache[tag] = story_records(imgs, fn, tag, model)
            save_pickle(cache, CACHE_DIR / "story_records.pkl")
            draw_story_figures(tag, cache[tag], RUN_DIR / "stories", STORY_PER_CAT)