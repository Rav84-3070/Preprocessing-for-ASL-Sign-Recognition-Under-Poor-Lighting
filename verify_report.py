# verify_report.py
# checks the numbers quoted in the report against the files evaluate.py writes.
# run it from the project folder after evaluate.py finishes:  python verify_report.py
import csv
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/svm")
TABLES, CACHE = RUN / "tables", RUN / "cache"
METHODS = ["none", "equalization", "gamma_fix", "clahe", "otsu", "local", "clahe+otsu"]
results, missing = [], []


def check(label, got, want):
    results.append((got == want, label, got, want))


def mcnemar(a, b):
    # exact two-sided test on paired right/wrong arrays -> (wrong->right, right->wrong, p)
    up, down = int((~a & b).sum()), int((a & ~b).sum())
    n = up + down
    if n == 0:
        return up, down, 1.0
    return up, down, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(up, down) + 1)) / 2 ** n)


def load_csv(name):
    path = TABLES / name
    if not path.exists():
        missing.append(str(path))
        return None
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_pickle(name):
    path = CACHE / name
    if not path.exists():
        missing.append(str(path))
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------- the test set (final_per_photo.csv), recomputed from the per-photo rows ----------
rows = load_csv("final_per_photo.csv")
if rows:
    per = {}
    for r in rows:
        per.setdefault((r["condition"], r["method"]), []).append(r)
    for k in per:
        per[k].sort(key=lambda r: r["photo"])          # same photo order for every method

    def det(c, m): return np.array([r["detected"] == "True" for r in per[(c, m)]])
    def ok(c, m): return np.array([r["correct"] == "True" for r in per[(c, m)]])
    def iou(c, m): return np.mean([float(r["iou"]) for r in per[(c, m)]])
    def pct(x): return f"{x:.0%}"

    # Table 1: accuracy (%) for every condition and method
    TABLE1 = {
        "gamma 1.0":            [81, 58, 69, 81, 8, 1, 10],      # the untouched photos
        "gamma 2.0":            [56, 38, 78, 57, 8, 6, 7],
        "gamma 3.0":            [26, 21, 71, 28, 3, 0, 3],
        "shade 0.9":            [58, 54, 60, 62, 1, 0, 3],
        "shade_wide 0.7":       [58, 40, 56, 60, 1, 0, 3],
        "shade_wide 0.9":       [25, 22, 49, 22, 0, 0, 0],
        "pipeline degradation": [60, 44, 61, 60, 1, 1, 1],       # the Albumentations copies
    }
    for cond, vals in TABLE1.items():
        for m, v in zip(METHODS, vals):
            check(f"Table 1  accuracy  {cond} / {m}", pct(ok(cond, m).mean()), f"{v}%")

    # numbers quoted in the text
    U, G2, G3, S9, W7, W9, P = "gamma 1.0", "gamma 2.0", "gamma 3.0", "shade 0.9", "shade_wide 0.7", "shade_wide 0.9", "pipeline degradation"
    check("untouched: detection, no preprocessing", pct(det(U, "none").mean()), "89%")
    check("pipeline copies: detection, no preprocessing", pct(det(P, "none").mean()), "75%")
    check("gamma 3.0: detection none", pct(det(G3, "none").mean()), "42%")
    check("gamma 3.0: detection Gamma Fix", pct(det(G3, "gamma_fix").mean()), "78%")
    up, down, p = mcnemar(ok(G3, "none"), ok(G3, "gamma_fix"))
    check("gamma 3.0: Gamma Fix wrong->right / right->wrong", (up, down), (32, 0))
    check("gamma 3.0: Gamma Fix p < 0.001", p < 0.001, True)

    # planned test: CLAHE vs none at shade wide 0.9
    up, down, p = mcnemar(det(W9, "none"), det(W9, "clahe"))
    check("shade wide 0.9: CLAHE detection found / lost", (up, down), (3, 2))
    check("shade wide 0.9: CLAHE detection p", f"{p:.3f}", "1.000")
    check("shade wide 0.9: detection none / CLAHE / Gamma Fix",
          (pct(det(W9, "none").mean()), pct(det(W9, "clahe").mean()), pct(det(W9, "gamma_fix").mean())), ("35%", "36%", "57%"))
    up, down, p = mcnemar(ok(W9, "none"), ok(W9, "clahe"))
    check("shade wide 0.9: CLAHE accuracy wrong->right / right->wrong", (up, down), (1, 3))
    check("shade wide 0.9: CLAHE accuracy p", f"{p:.3f}", "0.625")
    up, down, p = mcnemar(ok(W9, "none"), ok(W9, "gamma_fix"))
    check("shade wide 0.9: Gamma Fix accuracy p", f"{p:.3f}", "0.002")
    check("shade wide 0.9: Gamma Fix detection p", f"{mcnemar(det(W9, 'none'), det(W9, 'gamma_fix'))[2]:.3f}", "0.002")
    check("shade wide 0.9: mean IoU none / CLAHE / Gamma Fix",
          (f"{iou(W9, 'none'):.2f}", f"{iou(W9, 'clahe'):.2f}", f"{iou(W9, 'gamma_fix'):.2f}"), ("0.19", "0.19", "0.33"))

    # shade 0.9 and how many photos had the hand darkened below half its brightness
    def covered(c): return int(sum(float(r["hand_kept"]) < 0.5 for r in per[(c, "none")]))
    check("shade 0.9: photos where the hand kept < 50% brightness", covered(S9), 23)
    check("shade wide 0.9: photos where the hand kept < 50% brightness", covered(W9), 72)
    check("shade 0.9: CLAHE p / Gamma Fix p both > 0.2",
          (mcnemar(ok(S9, "none"), ok(S9, "clahe"))[2] > 0.2, mcnemar(ok(S9, "none"), ok(S9, "gamma_fix"))[2] > 0.2), (True, True))

    # cost on lit photos
    up, down, p = mcnemar(ok(U, "none"), ok(U, "gamma_fix"))
    check("untouched: Gamma Fix wrong->right / right->wrong", (up, down), (0, 8))
    check("untouched: Gamma Fix p", f"{p:.3f}", "0.008")
    check("untouched: Equalization wrong->right / right->wrong",
          mcnemar(ok(U, "none"), ok(U, "equalization"))[:2], (0, 16))
    for c in (G2, W7, P):
        check(f"{c}: Equalization p < 0.05", mcnemar(ok(c, "none"), ok(c, "equalization"))[2] < 0.05, True)
    for m in ("otsu", "local", "clahe+otsu"):
        check(f"pipeline copies: {m} wrong->right / right->wrong", mcnemar(ok(P, "none"), ok(P, m))[:2], (0, 42))
    check("masking methods <= 10% accuracy in every condition",
          all(ok(c, m).mean() <= 0.10 + 1e-9 for c in TABLE1 for m in ("otsu", "local", "clahe+otsu")), True)

    # the 91%: letter right when MediaPipe found the hand, untouched photos, no preprocessing
    d, o = det(U, "none"), ok(U, "none")
    check("untouched: hands found (of 72)", int(d.sum()), 64)
    check("untouched: right letter among found hands", int((o & d).sum()), 58)
    check("untouched: accuracy when the hand is found", pct((o & d).sum() / d.sum()), "91%")
    # what SVM.py prints for the Albumentations copies: detection 0.75, acc_given_detected 0.796, overall 0.597
    d, o = det(P, "none"), ok(P, "none")
    check("SVM.py cross-check (pipeline copies): detection / acc given detected / overall",
          (f"{d.mean():.3f}", f"{(o & d).sum() / d.sum():.3f}", f"{o.mean():.3f}"), ("0.750", "0.796", "0.597"))

# ---------- validation sweeps (sweep_valid.pkl) ----------
sw = load_pickle("sweep_valid.pkl")
if sw:
    def vd(fam, lvl, m): return sw[fam][lvl][m]["det"]
    for fam, lvl, vals in [("gamma", 3.0, (33, 74, 35)), ("shade_wide", 0.9, (39, 65, 40))]:
        check(f"validation {fam} {lvl}: detection none / Gamma Fix / CLAHE",
              tuple(pct(vd(fam, lvl, m).mean()) for m in ("none", "gamma_fix", "clahe")), tuple(f"{v}%" for v in vals))
    b, g = vd("gamma", 3.0, "none"), vd("gamma", 3.0, "gamma_fix")
    check("validation gamma 3.0: Gamma Fix photos gained / lost", (int((~b & g).sum()), int((b & ~g).sum())), (30, 1))
    b, g = vd("shade_wide", 0.9, "none"), vd("shade_wide", 0.9, "gamma_fix")
    check("validation shade wide 0.9: Gamma Fix photos gained / lost", (int((~b & g).sum()), int((b & ~g).sum())), (19, 0))
    check("validation shade wide 0.9: Equalization detection", pct(vd("shade_wide", 0.9, "equalization").mean()), "44%")
    check("validation gamma 0.3: detection none / Gamma Fix", (pct(vd("gamma", 0.3, "none").mean()), pct(vd("gamma", 0.3, "gamma_fix").mean())), ("68%", "21%"))
    check("validation gamma 1.0: detection none / CLAHE", (pct(vd("gamma", 1.0, "none").mean()), pct(vd("gamma", 1.0, "clahe").mean())), ("89%", "92%"))
    check("validation shade 0.95: detection Gamma Fix / CLAHE / none",
          tuple(pct(vd("shade", 0.95, m).mean()) for m in ("gamma_fix", "clahe", "none")), ("76%", "71%", "68%"))

# ---------- the CLAHE search (clahe_sweep.pkl and run_info.json) ----------
cs = load_pickle("clahe_sweep.pkl")
info_path = CACHE / "run_info.json"
if cs and info_path.exists():
    s = json.load(open(info_path))["CLAHE_SETTINGS"]
    cfg = (float(s["clip"]), int(s["tile"]), float(s["blend"]))
    check("CLAHE setting that won the search (clip, tile, blend)", cfg, (0.5, 4, 0.5))
    check("number of CLAHE settings tried", len(next(iter(cs.values()))) - 1, 24)
    mean = lambda key: np.mean([res[key]["ok"].mean() for res in cs.values()])
    check("CLAHE search: mean accuracy, none vs winning setting", (pct(mean("none")), pct(mean(cfg))), ("56%", "56%"))
elif cs:
    missing.append(str(info_path))

# ---------- the extra shade check from 0.9 to 1.0 (zoom_test.pkl) ----------
zt = load_pickle("zoom_test.pkl")
if zt:
    z = zt["shade_wide"][1.0]
    check("test, shade wide 1.0: detection none / CLAHE / Gamma Fix",
          tuple(pct(z[m]["det"].mean()) for m in ("none", "clahe", "gamma_fix")), ("14%", "19%", "46%"))
    check("test, shade wide 1.0: Gamma Fix detection p < 0.001", mcnemar(z["none"]["det"], z["gamma_fix"]["det"])[2] < 0.001, True)

# ---------- the data splits ----------
for folder, n in (("train", 504), ("valid", 144), ("test", 72), ("test_degredation", 72)):
    p = Path("Data") / folder
    if p.is_dir():
        check(f"Data/{folder}: number of photos", sum(1 for f in p.iterdir() if f.suffix.lower() in (".jpg", ".jpeg")), n)
    else:
        missing.append(str(p))

# ---------- summary ----------
bad = [r for r in results if not r[0]]
for good, label, got, want in results:
    if not good:
        print(f"FAIL  {label}\n        got {got}   report says {want}")
print(f"\n{len(results) - len(bad)} of {len(results)} checks match the report")
if missing:
    print("\nnot found, so their checks were skipped:")
    for m in missing:
        print("  ", m)
print("\nnot checked here (they come from other scripts): the six cross validation scores and the kNN 78% (classifier.py),")
print("the Albumentations settings (Artificial_Degradation.py), and the classifier figures on slide 4.")
sys.exit(1 if bad or missing else 0)
