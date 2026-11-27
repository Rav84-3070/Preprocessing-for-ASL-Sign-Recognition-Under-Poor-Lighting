"""
show_degradations.py: every degradation on the SAME image, side by side.

Row 1: the original, then gamma darkening / washing out (brightness changed everywhere)
Row 2: the original, then the left-side shadow at increasing strength, then the pipeline
       degradation (the images in Data/test_degredation)
Row 3: the original, then a wide shadow that reaches across onto the hand

It uses the degradation functions and levels from evaluate.py, so it always matches what the
experiments use: add a level to DEGRADATIONS in evaluate.py and it shows up here.

Run:  python show_degradations.py        (needs Data/test; Data/test_degredation is optional)
"""
import cv2
import matplotlib.pyplot as plt

import evaluate as E

IMAGE_INDEX = 0           # which test image to show (index into the sorted Data/test folder)
IMAGE_NAME = None         # or part of a filename, e.g. "B15", to pick by name instead
MAX_SIDE = 500            # panels are shrunk to this many pixels for plotting
OUT_PATH = E.OUT_DIR / "degradations_overview.png"


def _describe(family, level):
    if family == "gamma":
        return f"gamma {level}\n" + ("washed out" if level < 1 else "darker")
    if family == "shade_wide":
        return f"wide shade {level}\nshadow over the hand"
    return f"shade {level}\nleft shadow"


def _panel(ax, img, title):
    small, _ = E._shrink(img, MAX_SIDE)
    ax.imshow(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(f"mean brightness {cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean():.0f} / 255", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def make_overview(sample, pipeline_img=None, path=OUT_PATH):
    """sample: a Sample from evaluate.load_split. pipeline_img: the same photo from
    Data/test_degredation (BGR), or None to leave that panel out."""
    rows = []
    for family, (fn, levels) in E.DEGRADATIONS.items():
        panels = [("original", sample.img)]
        for lvl in levels:
            if lvl != E.NEUTRAL[family]:
                panels.append((_describe(family, lvl), fn(sample.img, lvl)))
        if family == "shade" and pipeline_img is not None:
            panels.append(("pipeline\n(albumentations)", pipeline_img))
        rows.append((family, panels))

    ncols = max(len(p) for _, p in rows)
    fig, axes = plt.subplots(len(rows), ncols, squeeze=False,
                             figsize=(2.15 * ncols, 3.7 * len(rows) + 0.8))
    for r, (family, panels) in enumerate(rows):
        for c in range(ncols):
            ax = axes[r, c]
            if c < len(panels):
                _panel(ax, panels[c][1], panels[c][0])
            else:
                ax.axis("off")
        axes[r, 0].set_ylabel({"gamma": "gamma\n(whole image)", "shade": "shade + pipeline\n(left shadow)",
                               "shade_wide": "wide shade\n(over the hand)"}.get(family, family), fontsize=11)
    fig.suptitle(f"Every degradation on one image  ({sample.name[:24]}, letter {sample.label})",
                 fontsize=12, y=0.995)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig.subplots_adjust(hspace=0.22, wspace=0.06)
    path = E.pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=170)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    test = E.load_split(E.TEST_DIR)
    if IMAGE_NAME is not None:
        matches = [s for s in test if IMAGE_NAME in s.name]
        if not matches:
            raise SystemExit(f"No test image has '{IMAGE_NAME}' in its name.")
        sample = matches[0]
    else:
        sample = test[IMAGE_INDEX]

    pipeline_img = None
    if E.DEGRADED_DIR.is_dir():
        same = [s for s in E.load_split(E.DEGRADED_DIR, label_dir=E.TEST_DIR) if s.name == sample.name]
        pipeline_img = same[0].img if same else None
    else:
        print(f"({E.DEGRADED_DIR} not found, leaving out the pipeline panel)")
    make_overview(sample, pipeline_img)