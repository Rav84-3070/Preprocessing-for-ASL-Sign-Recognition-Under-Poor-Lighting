# evaluate.py
# degrade -> preprocess -> mediapipe -> svm -> letter, scored on the validation and test photos.
# everything is cached so figures and tables can be rebuilt later without rerunning mediapipe (draw_all)

import csv
import json
import math
import pathlib
import pickle
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.base import clone

from hand import get_landmarks
from kNN import landmarks_to_features, knn
from SVM import train, evaluate as svm_evaluate
from Preprocessing_Methods import (apply_equalization, apply_clahe, apply_otsu,
                                   apply_local_threshold, apply_gamma_correction)

# ---- config ----
DATA = pathlib.Path("Data")
TRAIN_DIR, VALID_DIR, TEST_DIR = DATA / "train", DATA / "valid", DATA / "test"
DEGRADED_DIR = DATA / "test_degredation"       # pipeline-degraded copies of the test photos
OUT_DIR = pathlib.Path("results")
SEED = 12

CLASSIFIER = "svm"                             # "svm" or "knn"
TRAIN_FEATS = "train_feats.npz"                # training landmarks, the file the svm module trains on
RUN_DIR = OUT_DIR / CLASSIFIER                 # svm and knn results never overwrite each other
CACHE_DIR, FIG_DIR, TABLE_DIR = RUN_DIR / "cache", RUN_DIR / "figures", RUN_DIR / "tables"

METHODS = ["none", "equalization", "gamma_fix", "clahe", "otsu", "local", "clahe+otsu"]
GAMMA_FIX = 0.5                                # gamma the gamma_fix method applies, below 1 brightens
LOCAL_BLOCK = 301                              # local threshold window at full size
LOCAL_MAX_SIDE = 640                           # local threshold runs at this longest side, full size is ~1s a photo (None = full size)

CLAHE_SETTINGS = dict(clip=2.0, tile=8, blend=1.0)   # blend 1 = full clahe, 0.5 = half mixed with the original
CLAHE_AUTO = True                              # use the clahe sweep's best setting for everything after it
RUN_CLAHE_SWEEP = True                         # slow, validation set
CLAHE_SWEEP_STRIDE = 3                         # every third validation photo
CLAHE_GRID = dict(clip=[0.5, 1.0, 2.0, 4.0], tile=[2, 4, 8], blend=[0.5, 1.0])
CLAHE_SWEEP_CONDITIONS = [("gamma", 1.0), ("gamma", 2.0), ("gamma", 3.0), ("shade_wide", 0.9)]

RUN_SWEEP = True                               # degradation sweep, validation set
SWEEP_STRIDE = 2
SWEEP_METHODS = METHODS                        # trim this list if the sweep takes too long

RUN_ZOOM = True                                # extra shade levels between 0.9 and 1.0, validation and test
ZOOM_LEVELS = [0.9, 0.92, 0.94, 0.96, 0.98, 1.0]
ZOOM_FAMILIES = ["shade", "shade_wide"]
ZOOM_METHODS = ["none", "equalization", "gamma_fix", "clahe"]
ZOOM_STRIDE = 2                                # validation only, the test set uses every photo

RUN_FINAL = True                               # test set with clahe frozen, the numbers to report
FINAL_CONDITIONS = [("gamma", 1.0), ("gamma", 2.0), ("gamma", 3.0), ("shade", 0.9), ("shade_wide", 0.7), ("shade_wide", 0.9)]
PRIMARY_CONDITION = "shade_wide 0.9"           # the one comparison planned before looking at test results
SHADOW_RATIO = 0.5   
SHOW_BANDS = False     # hand counts as "in shadow" below this fraction of its brightness

RUN_STORIES = True
STORY_METHODS = ["clahe", "otsu", "clahe+otsu"]   # one story figure per method and degradation
STORY_PER_CAT = 1
CACHE_MAX_SIDE = 640                           # longest side of the saved thumbnails
RUN_EXAMPLES = True                            # one photo under every degradation
EXAMPLE_INDEX = 0

# ---- data ----
@dataclass
class Sample:
    name: str                  # file stem
    img: np.ndarray            # bgr
    label: str                 # true letter
    box: tuple | None          # dataset hand box (x1, y1, x2, y2)


def load_split(img_dir, label_dir=None, limit=None):
    # letter + box come from the pascal voc xml with the same (or same short) name, limit = only the first n photos
    img_dir = pathlib.Path(img_dir)
    label_dir = pathlib.Path(label_dir or img_dir)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"folder not found: {img_dir.resolve()}")
    samples, missing = [], 0
    for p in sorted(q for q in img_dir.iterdir() if q.suffix.lower() in (".jpg", ".jpeg"))[:limit]:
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
        print(f"  warning: {missing}/{len(samples)} photos in {img_dir} had no xml (no box)")
    return samples


def check_data(valid, test, degraded):
    train_files = [p for p in TRAIN_DIR.iterdir() if p.suffix.lower() in (".jpg", ".jpeg")]
    print(f"\ntrain: {len(train_files)} photos (not loaded, the svm trains from {TRAIN_FEATS})")
    for title, samples in (("valid", valid), ("test", test)):
        print(f"\n{title}: {len(samples)} photos, {sum(s.box is not None for s in samples)} with boxes, "
              f"{len({s.img.shape[:2] for s in samples})} distinct sizes")
        print("  letters:", dict(sorted(Counter(s.label for s in samples).items())))
    short = lambda names: {n.split("_")[0] for n in names}
    test_keys = short(s.name for s in test)
    for title, names in (("train", [p.stem for p in train_files]), ("valid", [s.name for s in valid])):
        shared = short(names) & test_keys                      # same photo in two splits would inflate accuracy
        print(f"  warning: {len(shared)} names appear in both {title} and test: {sorted(shared)[:5]}" if shared
              else f"  no shared names between {title} and test")
    print("  degraded set matches test set filenames:", {s.name for s in test} == {s.name for s in degraded})

# ---- preprocessing (the functions come from preprocessing_methods) ----
def clahe_with(img, clip=2.0, tile=8, blend=1.0):
    out = apply_clahe(img, clip, (tile, tile))
    return out if blend >= 1.0 else cv2.addWeighted(out, blend, img, 1.0 - blend, 0)   # blend is the only part added here


def local_binary(img):
    # apply_local_threshold on a smaller copy (window scaled with it), mask scaled back up
    s = min(1.0, LOCAL_MAX_SIDE / max(img.shape[:2])) if LOCAL_MAX_SIDE else 1.0
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    mask = apply_local_threshold(small, block_size=max(3, int(LOCAL_BLOCK * s) | 1)).astype(np.uint8) * 255
    return cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) if s < 1 else mask


def isolate(img, binarize):
    # a threshold gives a 0/255 mask, this turns it into "the hand with the background blacked out"
    h, w = img.shape[:2]
    binary = binarize(cv2.GaussianBlur(img, (5, 5), 0))
    k = max(3, int(0.01 * min(h, w)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    best = None
    for polarity in (binary, 255 - binary):                    # the threshold doesn't say which side is the hand
        m = cv2.morphologyEx(cv2.morphologyEx(polarity, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))    # biggest region
        if stats[i, cv2.CC_STAT_AREA] < 0.02 * h * w:
            continue
        comp = labels == i
        border = comp[0].sum() + comp[-1].sum() + comp[:, 0].sum() + comp[:, -1].sum()
        if best is None or border < best[0]:                   # the hand touches the image edge less than the background does
            best = (border, comp, stats[i])
    if best is None:
        return np.zeros_like(img), None
    _, comp, st = best
    x, y, bw, bh = (int(v) for v in st[:4])
    return np.where(comp[..., None], img, 0).astype(np.uint8), (x, y, x + bw, y + bh)


def run_method(name, img):
    # returns (image mediapipe sees, region box or None)
    if name == "none":
        return img, None
    if name == "equalization":
        return apply_equalization(img), None
    if name == "gamma_fix":
        return apply_gamma_correction(img, GAMMA_FIX), None
    if name == "clahe":
        return clahe_with(img, **CLAHE_SETTINGS), None
    src = clahe_with(img, **CLAHE_SETTINGS) if name == "clahe+otsu" else img
    return isolate(src, local_binary if name == "local" else apply_otsu)


PREPROCESS = {m: (lambda img, m=m: run_method(m, img)[0]) for m in METHODS}

# ---- classifier ----
def fit_model():
    if not pathlib.Path(TRAIN_FEATS).exists():
        raise FileNotFoundError(f"{TRAIN_FEATS} not found, it comes from the classifier script")
    if CLASSIFIER == "svm":
        return train(TRAIN_FEATS)                              # svm module: its model, fit on the saved landmarks
    d = np.load(TRAIN_FEATS)
    return clone(knn).fit(d["X"], d["y"])

# ---- scoring one photo, one condition ----
def box_iou(a, b):
    ix, iy = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: max(0, r[2] - r[0]) * max(0, r[3] - r[1])
    union = area(a) + area(b) - ix * iy
    return ix * iy / union if union else 0.0


def landmark_box(lms, shape):
    h, w = shape[:2]
    xs, ys = [p.x * w for p in lms], [p.y * h for p in lms]
    return (int(max(0, min(xs))), int(max(0, min(ys))), int(min(w - 1, max(xs))), int(min(h - 1, max(ys))))


def read_hand(proc, s, model):
    lms = get_landmarks(proc)
    if lms is None:                                            # no hand counts as wrong, iou 0
        return dict(det=False, iou=0.0, pred=None, ok=False, lms=None, box=None)
    box = landmark_box(lms, proc.shape)
    pred = str(model.predict([landmarks_to_features(lms, proc.shape)])[0])
    return dict(det=True, iou=box_iou(box, s.box) if s.box else 0.0, pred=pred, ok=pred == s.label,
                lms=[(p.x, p.y, p.z) for p in lms], box=box)


def hand_kept(original, degraded, box):
    # how much of its brightness the hand kept, mean gray inside the dataset box after / before
    if box is None:
        return float("nan")
    h, w = original.shape[:2]
    x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x2 <= x1 or y2 <= y1:
        return float("nan")
    gray = lambda im: cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).mean()
    return float(gray(degraded) / max(gray(original), 1e-6))


def score_methods(samples, degrade, methods, model, originals=None):
    # degrade each photo once, then run every method on it
    out = {m: {"det": [], "iou": [], "ok": []} for m in methods}
    kept = []
    for s in samples:
        deg = degrade(s.img)
        kept.append(hand_kept(originals[s.name] if originals else s.img, deg, s.box))   # originals only for already-degraded photos
        for m, fn in methods.items():
            r = read_hand(fn(deg), s, model)
            for k in out[m]:
                out[m][k].append(r[k])
    res = {m: {k: np.array(v) for k, v in d.items()} for m, d in out.items()}
    return res, dict(kept=np.array(kept), names=[s.name for s in samples], labels=[s.label for s in samples])


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - half, c + half


def mcnemar(a, b):
    # exact test on paired right/wrong arrays -> (wrong->right, right->wrong, p)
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
    path = pathlib.Path(path)
    return pickle.load(open(path, "rb")) if path.exists() else None


def write_csv(path, header, rows):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([round(float(v), 4) if isinstance(v, (float, np.floating)) else v for v in r])


def elapsed(t0):
    return f"{(time.time() - t0) / 60:.1f} min"

# ---- degradations ----
def shade_degrade(img, strength, reach=1.0):
    # darkens the left edge, fades to nothing on the right. reach > 1 pushes the shadow over the hand
    x = np.linspace(0, 1, img.shape[1])
    ramp = np.linspace(1 - strength, 1, img.shape[1]) if reach == 1.0 else 1 - strength * (1 - x) ** (1 / reach)
    return (img * ramp[None, :, None]).astype(np.uint8)


DEGRADATIONS = {                                # family -> function(img, level)
    "gamma": apply_gamma_correction,            # same lookup table as the gamma fix, gamma > 1 darkens
    "shade": shade_degrade,
    "shade_wide": lambda img, strength: shade_degrade(img, strength, reach=3.0),
}
LEVELS = {"gamma": [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0],
          "shade": [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95],
          "shade_wide": [0.5, 0.7, 0.9]}
NEUTRAL = {"gamma": 1.0, "shade": 0.0, "shade_wide": None}   # level that leaves the photo unchanged
METHOD_COLORS = {"none": "#555555", "equalization": "#9c755f", "gamma_fix": "#59a14f", "clahe": "#4e79a7",
                 "otsu": "#e15759", "local": "#edc948", "clahe+otsu": "#b07aa1"}

# ---- sweeps (degradation levels, and the extra shade levels) ----
def run_sweep(samples, model, grid, methods, stride=1):
    # results[family][level] = {method: arrays}
    samples, results = samples[::stride], {}
    for fam, levels in grid.items():
        results[fam] = {}
        for lvl in levels:
            res, _ = score_methods(samples, lambda img: DEGRADATIONS[fam](img, lvl), {m: PREPROCESS[m] for m in methods}, model)
            results[fam][lvl] = res
            print(f"  {fam} {lvl}: detection " + "  ".join(f"{m} {res[m]['det'].mean():.0%}" for m in res))
    return results


def methods_of(results):
    return list(next(iter(next(iter(results.values())).values())))


def print_sweep(results):
    methods = methods_of(results)
    tables = [("det", "hand detection rate", "{:>12.0%}"),
              ("iou", "mean iou (mediapipe box vs dataset box, missed hand = 0)", "{:>12.2f}"),
              ("ok", "gesture accuracy (missed hand = wrong)", "{:>12.0%}")]
    for fam, levels in results.items():
        for key, title, fmt in tables:
            print(f"\n[{fam}] {title}")
            print(f"{'level':>9s}" + "".join(f"{m:>13s}" for m in methods))
            for lvl, res in levels.items():
                tag = " (none)" if lvl == NEUTRAL[fam] else ""
                print(f"{str(lvl) + tag:>9s}" + "".join(" " + fmt.format(res[m][key].mean()) for m in methods))
        print(f"\n[{fam}] photos rescued / lost vs no preprocessing (detection)")
        print(f"{'level':>9s}" + "".join(f"{m:>13s}" for m in methods[1:]))
        for lvl, res in levels.items():
            b = res["none"]["det"]
            print(f"{str(lvl):>9s}" + "".join(f"{'+%d/-%d' % ((~b & res[m]['det']).sum(), (b & ~res[m]['det']).sum()):>13s}" for m in methods[1:]))


def print_zoom_tests(results):
    # paired tests against no preprocessing, level by level
    print("\npaired tests vs no preprocessing (exact mcnemar, exploratory)")
    for fam, levels in results.items():
        print(f"\n[{fam}]")
        print(f"{'level':>7s} {'method':>13s} {'detect':>7s} {'p(detect)':>10s} {'accuracy':>9s} {'wrong->right / right->wrong':>28s} {'p(acc)':>7s}")
        for lvl, res in levels.items():
            for m in list(res)[1:]:
                up, down, pa = mcnemar(res["none"]["ok"], res[m]["ok"])
                print(f"{lvl:7.2f} {m:>13s} {res[m]['det'].mean():7.0%} {mcnemar(res['none']['det'], res[m]['det'])[2]:10.3f} "
                      f"{res[m]['ok'].mean():9.0%} {f'+{up} / -{down}':>28s} {pa:7.3f}")


def plot_sweep(results, path, title=""):
    metrics = [("det", "hand detection rate", True), ("iou", "mean iou", False), ("ok", "gesture accuracy", True)]
    fig, axes = plt.subplots(len(results), 3, figsize=(15, 3.8 * len(results)), squeeze=False)
    for r, (fam, levels) in enumerate(results.items()):
        xs = np.arange(len(levels))
        for c, (key, name, band) in enumerate(metrics):
            ax = axes[r, c]
            for m in methods_of(results):
                ax.plot(xs, [res[m][key].mean() for res in levels.values()], marker="o", color=METHOD_COLORS[m], label=m)
                if band and SHOW_BANDS:                                       # 95% wilson band
                    ci = np.array([wilson(res[m][key].sum(), len(res[m][key])) for res in levels.values()])
                    ax.fill_between(xs, ci[:, 0], ci[:, 1], color=METHOD_COLORS[m], alpha=0.10)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{l}\n(none)" if l == NEUTRAL[fam] else str(l) for l in levels], fontsize=8)
            ax.set_ylim(0, 1)
            ax.set_title(f"{name}  [{fam}]", fontsize=10)
            ax.set_xlabel("gamma (<1 brighter, >1 darker)" if fam == "gamma" else "shadow strength")
            ax.grid(alpha=0.3)
            if r == 0 and c == 0:
                ax.legend(fontsize=8)
    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)


def sweep_rows(results, tag):
    rows = []
    for fam, levels in results.items():
        for lvl, res in levels.items():
            for m, v in res.items():
                n = len(v["ok"])
                dlo, dhi = wilson(v["det"].sum(), n)
                alo, ahi = wilson(v["ok"].sum(), n)
                up, down, pa = mcnemar(res["none"]["ok"], v["ok"])
                rows.append([tag, fam, lvl, m, n, v["det"].mean(), dlo, dhi, v["ok"].mean(), alo, ahi, v["iou"].mean(), up, down, pa,
                             mcnemar(res["none"]["det"], v["det"])[2]])
    return rows


SWEEP_HEADER = ["set", "family", "level", "method", "n", "detection", "det_lo", "det_hi", "accuracy", "acc_lo", "acc_hi", "mean_iou",
                "wrong_to_right", "right_to_wrong", "p_acc", "p_det"]


def show_sweep(results, tag, title, zoom=False):
    print_sweep(results)
    if zoom:
        print_zoom_tests(results)
    plot_sweep(results, FIG_DIR / f"{tag}.png", title)
    write_csv(TABLE_DIR / f"{tag}.csv", SWEEP_HEADER, sweep_rows(results, tag))

# ---- clahe settings sweep ----
def sweep_clahe(samples, model, stride=1):
    # results[(family, level)] = {"none": arrays, (clip, tile, blend): arrays, ...}
    cfgs = [(c, t, b) for c in CLAHE_GRID["clip"] for t in CLAHE_GRID["tile"] for b in CLAHE_GRID["blend"]]
    methods = {"none": lambda img: img, **{cfg: (lambda img, cfg=cfg: clahe_with(img, *cfg)) for cfg in cfgs}}
    results = {}
    for fam, lvl in CLAHE_SWEEP_CONDITIONS:
        res, _ = score_methods(samples[::stride], lambda img: DEGRADATIONS[fam](img, lvl), methods, model)
        results[(fam, lvl)] = res
        print(f"  {fam} {lvl}: no preprocessing {res['none']['ok'].mean():.0%} accuracy, best clahe setting "
              f"{max(res[c]['ok'].mean() for c in cfgs):.0%}  ({len(res['none']['ok'])} photos, {len(cfgs)} settings)")
    return results


def best_clahe(results):
    # best mean accuracy over every condition, the lit photos too so a setting that hurts normal photos can't win
    cfgs = [k for k in next(iter(results.values())) if k != "none"]
    return max(cfgs, key=lambda c: np.mean([res[c]["ok"].mean() for res in results.values()]))


def print_clahe_sweep(results):
    cur = (CLAHE_SETTINGS["clip"], CLAHE_SETTINGS["tile"], CLAHE_SETTINGS["blend"])
    for (fam, lvl), res in results.items():
        b = res["none"]
        print(f"\n[{fam} {lvl}]  {len(b['ok'])} photos.  no preprocessing: detected {b['det'].mean():.0%}, "
              f"accuracy {b['ok'].mean():.0%}, iou {b['iou'].mean():.2f}")
        print(f"{'clip':>6s} {'tile':>5s} {'blend':>6s} {'detect':>8s} {'accuracy':>9s} {'vs none':>8s} {'iou':>6s}   wrong->right / right->wrong")
        for cfg in sorted((k for k in res if k != "none"), key=lambda k: (-res[k]["ok"].mean(), -res[k]["det"].mean())):
            v = res[cfg]
            print(f"{cfg[0]:6.1f} {cfg[1]:5d} {cfg[2]:6.1f} {v['det'].mean():8.0%} {v['ok'].mean():9.0%} "
                  f"{(v['ok'].mean() - b['ok'].mean()) * 100:+7.0f}p {v['iou'].mean():6.2f}   "
                  f"+{(~b['ok'] & v['ok']).sum()} / -{(b['ok'] & ~v['ok']).sum()}{'   <- current setting' if cfg == cur else ''}")
    best = best_clahe(results)
    print(f"\nmean accuracy over the {len(results)} conditions: no preprocessing "
          f"{np.mean([r['none']['ok'].mean() for r in results.values()]):.0%}, best clahe setting "
          f"{np.mean([r[best]['ok'].mean() for r in results.values()]):.0%} (clip {best[0]}, tile {best[1]}x{best[1]}, blend {best[2]})")
    print(f"best of {len(next(iter(results.values()))) - 1} settings picked on these same photos, so it is optimistic; the test set gives the real number")


def plot_clahe_sweep(results, out_dir, metric="ok"):
    # green = clahe better than no preprocessing, red = worse (percentage points)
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
            ax.set_title(f"{cond[0]} {cond[1]}  (no clahe: {res['none'][metric].mean():.0%})   blend {blend}", fontsize=9)
            if c == 0:
                ax.set_ylabel("clip limit")
            if r == len(results) - 1:
                ax.set_xlabel("tiles per side")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label=f"change in {word} vs no preprocessing (points)")
    cbar.ax.yaxis.set_major_formatter(lambda x, pos: f"{x * 100:+.0f}")
    fig.suptitle(f"clahe settings: change in {word} (validation photos)", fontsize=12)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / f"clahe_sweep_{word.split()[-1]}.png", dpi=170)
    plt.close(fig)


def show_clahe_sweep(results):
    print_clahe_sweep(results)
    plot_clahe_sweep(results, FIG_DIR, "ok")
    plot_clahe_sweep(results, FIG_DIR, "det")
    rows = []
    for (fam, lvl), res in results.items():
        b = res["none"]
        for cfg in (k for k in res if k != "none"):
            v = res[cfg]
            rows.append([f"{fam} {lvl}", *cfg, len(v["ok"]), v["det"].mean(), v["ok"].mean(), v["iou"].mean(),
                         b["det"].mean(), b["ok"].mean(), int((~b["ok"] & v["ok"]).sum()), int((b["ok"] & ~v["ok"]).sum())])
    write_csv(TABLE_DIR / "clahe_sweep.csv", ["condition", "clip", "tile", "blend", "n", "detection", "accuracy", "mean_iou",
                                              "none_detection", "none_accuracy", "wrong_to_right", "right_to_wrong"], rows)

# ---- final comparison (test set) ----
def final_comparison(conditions, model):
    results = {}
    for label, samples, degrade, originals in conditions:
        res, info = score_methods(samples, degrade, PREPROCESS, model, originals)
        results[label] = dict(res=res, **info)
        print(f"  {label} ({len(samples)} photos): " + "   ".join(f"{m} {res[m]['ok'].mean():.0%}" for m in res))
    return results


def print_final(results, clahe):
    print(f"\nfinal comparison on the test set. clahe: clip {clahe['clip']}, tile {clahe['tile']}x{clahe['tile']}, "
          f"blend {clahe['blend']}. classifier: {CLASSIFIER}")
    for label, r in results.items():
        base, n = r["res"]["none"], len(r["res"]["none"]["ok"])
        print(f"\n[{label}]  {n} photos{'   <-- primary comparison' if label == PRIMARY_CONDITION else ''}")
        print(f"{'method':>12s} {'detect':>7s} {'p(detect)':>10s} {'accuracy':>9s} {'95% interval':>14s} {'vs none':>8s}"
              f" {'wrong->right / right->wrong':>29s} {'p(acc)':>7s} {'iou':>5s}")
        for m, v in r["res"].items():
            lo, hi = wilson(v["ok"].sum(), n)
            if m == "none":
                diff = moves = p = pd = "-"
            else:
                up, down, pa = mcnemar(base["ok"], v["ok"])
                diff, moves, p, pd = f"{(v['ok'].mean() - base['ok'].mean()) * 100:+.0f}p", f"+{up} / -{down}", f"{pa:.3f}", f"{mcnemar(base['det'], v['det'])[2]:.3f}"
            print(f"{m:>12s} {v['det'].mean():7.0%} {pd:>10s} {v['ok'].mean():9.0%} {f'[{lo:.0%}, {hi:.0%}]':>14s} {diff:>8s}"
                  f" {moves:>29s} {p:>7s} {v['iou'].mean():5.2f}")
    print("\np = exact mcnemar test against no preprocessing on the same photos")
    print("only the primary comparison was planned in advance, the rest is exploratory (many comparisons, small set)")


def print_primary(results):
    r = results.get(PRIMARY_CONDITION)
    if not r:
        return
    b, c = r["res"]["none"], r["res"]["clahe"]
    ud, dd, pd = mcnemar(b["det"], c["det"])
    ua, da, pa = mcnemar(b["ok"], c["ok"])
    print(f"\nprimary comparison ({PRIMARY_CONDITION}, {len(b['ok'])} test photos, clahe vs no preprocessing)")
    print(f"  hand detected:  {b['det'].mean():.0%} -> {c['det'].mean():.0%}   (+{ud} found / -{dd} lost, mcnemar p = {pd:.3f})")
    print(f"  letter correct: {b['ok'].mean():.0%} -> {c['ok'].mean():.0%}   (+{ua} / -{da}, mcnemar p = {pa:.3f})")


def print_shadow_analysis(results):
    # splits each shadow condition by whether the shadow actually landed on the hand
    print(f"\ndid the shadow cover the hand?  'in shadow' = hand kept less than {SHADOW_RATIO:.0%} of its brightness")
    print("groups are small and the same photos show up in several conditions, so the tables shouldn't be added together")
    for label, r in results.items():
        if not label.startswith(("shade", "pipeline")):
            continue
        for name, idx in ((f"hand in shadow (kept < {SHADOW_RATIO:.0%})", np.where(r["kept"] < SHADOW_RATIO)[0]),
                          (f"hand mostly lit (kept >= {SHADOW_RATIO:.0%})", np.where(r["kept"] >= SHADOW_RATIO)[0])):
            if len(idx) == 0:
                continue
            print(f"\n[{label}]  {name}:  {len(idx)} of {len(r['kept'])} photos, hand kept {np.mean(r['kept'][idx]):.0%} on average")
            print(f"{'method':>12s} {'detect':>7s} {'p(detect)':>10s} {'accuracy':>9s} {'wrong->right / right->wrong':>29s} {'p(acc)':>7s}")
            base = r["res"]["none"]
            for m, v in r["res"].items():
                if m == "none":
                    moves = p = pd = "-"
                else:
                    up, down, pa = mcnemar(base["ok"][idx], v["ok"][idx])
                    moves, p, pd = f"+{up} / -{down}", f"{pa:.3f}", f"{mcnemar(base['det'][idx], v['det'][idx])[2]:.3f}"
                print(f"{m:>12s} {v['det'][idx].mean():7.0%} {pd:>10s} {v['ok'][idx].mean():9.0%} {moves:>29s} {p:>7s}")


def plot_final(results, path, clahe):
    labels, methods = list(results), list(PREPROCESS)
    xs, width = np.arange(len(labels)), 0.8 / len(methods)
    fig, axes = plt.subplots(1, 2, figsize=(max(12, 2.4 * len(labels)), 4.8), sharey=True)
    for ax, (key, title) in zip(axes, [("ok", "gesture accuracy (missed hand = wrong)"), ("det", "hand detection rate")]):
        for j, m in enumerate(methods):
            vals = np.array([results[l]["res"][m][key].mean() for l in labels])
            ci = np.array([wilson(results[l]["res"][m][key].sum(), len(results[l]["res"][m][key])) for l in labels])
            err = [vals - ci[:, 0], ci[:, 1] - vals] if SHOW_BANDS else None
            ax.bar(xs + (j - (len(methods) - 1) / 2) * width, vals, width, yerr=err,
                   capsize=2, color=METHOD_COLORS[m], label=m)
        ax.set_xticks(xs)
        ax.set_xticklabels([l.replace(" ", "\n", 1) for l in labels], fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), fontsize=9, frameon=False)
    n = len(results[labels[0]]["res"]["none"]["ok"])
    fig.suptitle(f"test set, clahe frozen at clip {clahe['clip']}, tile {clahe['tile']}x{clahe['tile']}, blend {clahe['blend']}  "
                f"({CLASSIFIER}, about {n} photos per condition{', 95% intervals' if SHOW_BANDS else ''})", fontsize=11)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(path, dpi=200)
    plt.close(fig)


def final_tables(results):
    rows, per = [], []
    for label, r in results.items():
        base, n = r["res"]["none"], len(r["res"]["none"]["ok"])
        for m, v in r["res"].items():
            dlo, dhi = wilson(v["det"].sum(), n)
            alo, ahi = wilson(v["ok"].sum(), n)
            up, down, pa = mcnemar(base["ok"], v["ok"])
            rows.append([label, m, n, v["det"].mean(), dlo, dhi, v["ok"].mean(), alo, ahi, v["iou"].mean(),
                         v["ok"].mean() - base["ok"].mean(), up, down, pa, mcnemar(base["det"], v["det"])[2]])
            per += [[label, m, r["names"][i], r["labels"][i], r["kept"][i], v["det"][i], v["iou"][i], v["ok"][i]] for i in range(n)]
    write_csv(TABLE_DIR / "final_summary.csv", ["condition", "method", "n", "detection", "det_lo", "det_hi", "accuracy", "acc_lo", "acc_hi",
                                                "mean_iou", "acc_change_vs_none", "wrong_to_right", "right_to_wrong", "p_acc", "p_det"], rows)
    write_csv(TABLE_DIR / "final_per_photo.csv", ["condition", "method", "photo", "letter", "hand_kept", "detected", "iou", "correct"], per)


def show_final(payload):
    res, cl = payload["results"], payload["clahe"]
    print_final(res, cl)
    print_primary(res)
    print_shadow_analysis(res)
    plot_final(res, FIG_DIR / "final_comparison.png", cl)
    final_tables(res)


def check_with_svm_module(test, model, final):
    # the svm module's own evaluate() on the untouched test photos, next to the numbers from this script
    r = final.get("gamma 1.0", {}).get("res", {}).get("none")
    if r is None:
        return
    theirs = svm_evaluate(model, [(s.img, s.label) for s in test], lambda im: im)
    mine = dict(detection=r["det"].mean(), acc_given_detected=r["ok"].sum() / max(r["det"].sum(), 1), overall_acc=r["ok"].mean())
    print("\ncross-check on the untouched test photos (svm module's evaluate vs this script)")
    for k in theirs:
        print(f"  {k:20s} svm module {theirs[k]:.3f}   this script {mine[k]:.3f}")

# ---- story figures: what each method did to a photo ----
# records are saved in cache/story_records.pkl with small jpgs in cache/thumbs, figures are drawn from those
# a record: set, method, name, label, gt_box, hw, otsu_box, detected, pred, correct, iou, mp_box, landmarks, thumb
COLORS = dict(gt=(0, 255, 0), mp=(255, 140, 0), otsu=(255, 40, 40), lm=(0, 220, 255))
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
STAGES = {m: ["none", m] for m in METHODS[1:]}
STAGES["clahe+otsu"] = ["none", "clahe", "clahe+otsu"]
STAGE_LABEL = {"none": "no preprocessing", "equalization": "after equalization", "gamma_fix": "after gamma fix",
               "clahe": "after clahe", "otsu": "after otsu\n(background removed)", "local": "after local threshold\n(background removed)",
               "clahe+otsu": "after clahe + otsu"}
CATEGORIES = {"helped": ("wrong -> right", "#2e9e5b"), "hurt": ("right -> wrong", "#d64545"),
              "both right": ("right either way", "#6b7280"), "both wrong": ("wrong either way", "#6b7280")}
VERDICT_COLOR = {"right": "#1f9d55", "wrong": "#d64545", "none": "#4b5563"}


def story_records(samples, degrade, tag, model):
    slug = "".join(ch if ch.isalnum() else "_" for ch in tag.lower()).strip("_")
    records = []
    for i, s in enumerate(x for x in samples if x.box is not None):
        deg = degrade(s.img)
        for method in METHODS:
            proc, region = run_method(method, deg)
            r = read_hand(proc, s, model)
            rel = f"thumbs/{slug}/{method.replace('+', '_')}/{s.name}.jpg"
            (CACHE_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
            scale = min(1.0, CACHE_MAX_SIDE / max(proc.shape[:2]))
            small = cv2.resize(proc, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else proc
            cv2.imwrite(str(CACHE_DIR / rel), small, [cv2.IMWRITE_JPEG_QUALITY, 90])
            records.append(dict(set=tag, method=method, name=s.name, label=s.label, gt_box=s.box, hw=s.img.shape[:2],
                                otsu_box=region, detected=r["det"], pred=r["pred"], correct=r["ok"], iou=r["iou"],
                                mp_box=r["box"], landmarks=r["lms"], thumb=rel))
        if (i + 1) % 20 == 0:
            print(f"    {tag}: {i + 1}/{len(samples)} photos")
    return records


def _panel(ax, rec, fs=10):
    vis = cv2.cvtColor(cv2.imread(str(CACHE_DIR / rec["thumb"])), cv2.COLOR_BGR2RGB)
    sh, sw = vis.shape[:2]
    f, t = sw / rec["hw"][1], max(2, sw // 250)

    def box(b, color):                                         # scaled to the thumbnail, kept inside the picture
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
    text = "no hand found" if not rec["detected"] else f"predicted: {rec['pred']}  ({verdict})\niou {rec['iou']:.2f}"
    ax.imshow(vis)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=fs, fontweight="bold", color="white",
            bbox=dict(facecolor=VERDICT_COLOR[verdict], alpha=0.92, pad=3, edgecolor="none"))


def _legend(fig):
    from matplotlib.lines import Line2D
    items = [("gt", "dataset box"), ("mp", "mediapipe box"), ("otsu", "region kept by the mask"), ("lm", "hand landmarks")]
    fig.legend(handles=[Line2D([0], [0], color=tuple(v / 255 for v in COLORS[k]), lw=3, label=lab) for k, lab in items],
               loc="lower center", ncol=4, fontsize=9, frameon=False)


def plot_story(by_img, tag, method, path, per_cat=1):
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
    fig.suptitle(f"{method} on {tag}\nall {len(by_img)} photos: letter guessed correctly {mean('none', 'correct'):.0%} -> "
                 f"{mean(method, 'correct'):.0%}   (helped {helped}, hurt {hurt})\nhand found {mean('none', 'detected'):.0%} -> "
                 f"{mean(method, 'detected'):.0%}, mean iou {mean('none', 'iou'):.2f} -> {mean(method, 'iou'):.2f}\n"
                 f"the examples are picked to show each case, not at random", fontsize=11, y=0.995)
    _legend(fig)
    plt.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.subplots_adjust(hspace=0.16, wspace=0.06)              # gap so the bottom of each photo shows
    plt.savefig(path, dpi=170)
    plt.close(fig)


def plot_gallery(by_img, tag, path, n=3):
    # every method side by side on the photos where they disagree the most
    def spread(d):
        ok = [d[m]["correct"] for m in METHODS]
        ious = [d[m]["iou"] for m in METHODS]
        return (any(ok) and not all(ok), max(ious) - min(ious))
    names = sorted(by_img, key=lambda k: spread(by_img[k]), reverse=True)[:n]
    if not names:
        return
    fig, axes = plt.subplots(len(names), len(METHODS), squeeze=False, figsize=(2.7 * len(METHODS), 4.0 * len(names) + 1.2))
    for r, name in enumerate(names):
        for c, m in enumerate(METHODS):
            _panel(axes[r, c], by_img[name][m], fs=8)
            if r == 0:
                axes[0, c].set_title(m, fontsize=11, fontweight="bold")
        axes[r, 0].set_ylabel(f"true letter {by_img[name]['none']['label']}", fontsize=11)
    fig.suptitle(f"every method on {tag}: the photos where they disagree the most", fontsize=12, y=0.995)
    _legend(fig)
    plt.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.subplots_adjust(hspace=0.14, wspace=0.05)
    plt.savefig(path, dpi=170)
    plt.close(fig)


def draw_story_figures(tag, records, out_dir, per_cat=1):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_img = {}
    for r in records:
        by_img.setdefault(r["name"], {})[r["method"]] = r
    by_img = {n: d for n, d in by_img.items() if all(m in d for m in METHODS)}
    slug = "".join(ch if ch.isalnum() else "_" for ch in tag.lower()).strip("_")
    for method in STORY_METHODS:
        plot_story(by_img, tag, method, out_dir / f"story_{slug}_{method.replace('+', '_')}.png", per_cat)
    plot_gallery(by_img, tag, out_dir / f"gallery_{slug}.png")


def redraw_story_figures(out_dir=None, per_cat=1, tags=None):
    cache = load_pickle(CACHE_DIR / "story_records.pkl") or {}
    if not cache:
        print(f"no story cache in {CACHE_DIR.resolve()}, run evaluate.py first")
    for tag, records in cache.items():
        if tags is None or tag in tags:
            print(f"  redrawing: {tag}")
            draw_story_figures(tag, records, out_dir or RUN_DIR / "stories", per_cat)


def degradation_examples(sample, path):
    # one photo under every degradation, no mediapipe needed
    rows = [(fam, [l for l in LEVELS[fam] + [1.0] if l != NEUTRAL[fam]] if fam != "gamma" else [l for l in LEVELS[fam] if l != 1.0])
            for fam in LEVELS]
    ncols = 1 + max(len(lv) for _, lv in rows)
    fig, axes = plt.subplots(len(rows), ncols, squeeze=False, figsize=(2.0 * ncols, 3.2 * len(rows) + 0.6))
    for r, (fam, levels) in enumerate(rows):
        panels = [("original", sample.img)] + [(f"{fam} {l}", DEGRADATIONS[fam](sample.img, l)) for l in levels]
        for c in range(ncols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(panels):
                img = panels[c][1]
                scale = 400 / max(img.shape[:2])
                ax.imshow(cv2.cvtColor(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
                ax.set_title(f"{panels[c][0]}\nbrightness {cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean():.0f}/255", fontsize=8)
    fig.suptitle(f"one photo ({sample.name[:20]}, letter {sample.label}) under every degradation", fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=170)
    plt.close(fig)

# ---- redraw everything from the cache ----
def draw_all():
    # no mediapipe, no classifier: only reads results/<classifier>/cache
    d = load_pickle(CACHE_DIR / "clahe_sweep.pkl")
    if d:
        show_clahe_sweep(d)
    for tag, title, zoom in (("sweep_valid", "degradation sweep (validation photos)", False),
                             ("zoom_valid", "shade 0.9 to 1.0 (validation photos)", True),
                             ("zoom_test", "shade 0.9 to 1.0 (test photos)", True)):
        d = load_pickle(CACHE_DIR / f"{tag}.pkl")
        if d:
            show_sweep(d, tag, title, zoom)
    d = load_pickle(CACHE_DIR / "final_results.pkl")
    if d:
        show_final(d)
    redraw_story_figures()
    if RUN_EXAMPLES:
        degradation_examples(load_split(TEST_DIR, limit=EXAMPLE_INDEX + 1)[EXAMPLE_INDEX], FIG_DIR / "degradation_examples.png")

# ---- main ----
if __name__ == "__main__":
    t_all = time.time()
    for d in (RUN_DIR, CACHE_DIR, FIG_DIR, TABLE_DIR):
        d.mkdir(parents=True, exist_ok=True)
    print(f"classifier: {CLASSIFIER}   (results go to {RUN_DIR})")

    print("loading data...")
    valid, test = load_split(VALID_DIR), load_split(TEST_DIR)
    degraded = load_split(DEGRADED_DIR, label_dir=TEST_DIR)
    check_data(valid, test, degraded)

    print(f"\nfitting the {CLASSIFIER} on {TRAIN_FEATS}...")
    model = fit_model()

    if RUN_CLAHE_SWEEP:
        t0 = time.time()
        print("\nclahe settings sweep (validation set)...")
        clahe_results = sweep_clahe(valid, model, CLAHE_SWEEP_STRIDE)
        save_pickle(clahe_results, CACHE_DIR / "clahe_sweep.pkl")
        show_clahe_sweep(clahe_results)
        print(f"  done in {elapsed(t0)}")
    if CLAHE_AUTO:
        saved = clahe_results if RUN_CLAHE_SWEEP else load_pickle(CACHE_DIR / "clahe_sweep.pkl")
        if saved:
            best = best_clahe(saved)
            CLAHE_SETTINGS.update(clip=best[0], tile=best[1], blend=best[2])
            print(f"\nclahe_auto: everything below uses clip {best[0]}, tile {best[1]}x{best[1]}, blend {best[2]}")
            print("  the degradation sweep uses the same validation photos that picked it, so its clahe rows are optimistic")
        else:
            print(f"\nclahe_auto is on but there is no clahe sweep yet, clahe stays at {CLAHE_SETTINGS}")

    if RUN_SWEEP:
        t0 = time.time()
        print("\ndegradation sweep (validation set)...")
        results = run_sweep(valid, model, LEVELS, SWEEP_METHODS, SWEEP_STRIDE)
        save_pickle(results, CACHE_DIR / "sweep_valid.pkl")
        show_sweep(results, "sweep_valid", "degradation sweep (validation photos)")
        print(f"  done in {elapsed(t0)}")

    if RUN_ZOOM:
        t0 = time.time()
        grid = {fam: ZOOM_LEVELS for fam in ZOOM_FAMILIES}
        for tag, samples, stride, title in (("zoom_valid", valid, ZOOM_STRIDE, "shade 0.9 to 1.0 (validation photos)"),
                                            ("zoom_test", test, 1, "shade 0.9 to 1.0 (test photos)")):
            print(f"\nshade zoom, {tag.split('_')[1]} set...")
            zoom = run_sweep(samples, model, grid, ZOOM_METHODS, stride)
            save_pickle(zoom, CACHE_DIR / f"{tag}.pkl")
            show_sweep(zoom, tag, title, zoom=True)
        print(f"  done in {elapsed(t0)}")

    if RUN_FINAL:
        t0 = time.time()
        print(f"\nfinal comparison on the test set, clahe frozen at {CLAHE_SETTINGS}...")
        conds = [(f"{fam} {lvl}", test, lambda img, f=DEGRADATIONS[fam], l=lvl: f(img, l), None) for fam, lvl in FINAL_CONDITIONS]
        conds.append(("pipeline degradation", degraded, lambda img: img, {s.name: s.img for s in test}))   # already degraded, so keep the originals
        final = final_comparison(conds, model)
        payload = dict(results=final, clahe=dict(CLAHE_SETTINGS), classifier=CLASSIFIER)
        save_pickle(payload, CACHE_DIR / "final_results.pkl")
        show_final(payload)
        check_with_svm_module(test, model, final)
        print(f"  done in {elapsed(t0)}")

    if RUN_STORIES:
        t0 = time.time()
        print("\nstory figures (test set)...")
        sets = [("gamma 3.0 dark", test, lambda img: apply_gamma_correction(img, 3.0)),
                ("gamma 0.4 washed out", test, lambda img: apply_gamma_correction(img, 0.4)),
                ("shade 0.6 left shadow", test, lambda img: shade_degrade(img, 0.6)),
                ("shade 0.9 wide shadow", test, lambda img: shade_degrade(img, 0.9, reach=3.0)),
                ("shade 0.98 wide shadow", test, lambda img: shade_degrade(img, 0.98, reach=3.0)),
                ("pipeline degradation", degraded, lambda img: img)]
        cache = load_pickle(CACHE_DIR / "story_records.pkl") or {}
        for tag, imgs, fn in sets:
            print(f"\n  story figures for: {tag}")
            cache[tag] = story_records(imgs, fn, tag, model)
            save_pickle(cache, CACHE_DIR / "story_records.pkl")     # saved after each set so a stop doesn't lose it
            draw_story_figures(tag, cache[tag], RUN_DIR / "stories", STORY_PER_CAT)
        print(f"  done in {elapsed(t0)}")

    if RUN_EXAMPLES:
        degradation_examples(test[EXAMPLE_INDEX], FIG_DIR / "degradation_examples.png")

    keep = ["CLASSIFIER", "TRAIN_FEATS", "METHODS", "GAMMA_FIX", "LOCAL_BLOCK", "LOCAL_MAX_SIDE", "CLAHE_SETTINGS", "CLAHE_AUTO",
            "CLAHE_GRID", "CLAHE_SWEEP_CONDITIONS", "CLAHE_SWEEP_STRIDE", "SWEEP_STRIDE", "SWEEP_METHODS", "LEVELS", "ZOOM_LEVELS",
            "ZOOM_FAMILIES", "ZOOM_METHODS", "ZOOM_STRIDE", "FINAL_CONDITIONS", "PRIMARY_CONDITION", "SHADOW_RATIO", "SEED"]
    (CACHE_DIR / "run_info.json").write_text(json.dumps({k: globals()[k] for k in keep}, indent=1, default=str))   # what this run used
    print(f"\nall done in {elapsed(t_all)}")
    for folder in (FIG_DIR, TABLE_DIR, RUN_DIR / "stories"):
        files = sorted(p.name for p in folder.glob("*") if p.is_file())
        print(f"  {folder}: {len(files)} files")