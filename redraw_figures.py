"""
redraw_figures.py: redraw figures from the saved results WITHOUT rerunning MediaPipe, CLAHE,
Otsu or the classifier. Run evaluate.py once first; it saves everything under results/<classifier>/.
Then edit and rerun this as often as you like.
"""
import evaluate as E

WHICH = E.CLASSIFIER              # "svm" or "knn": which run's saved results to redraw
RUN = E.OUT_DIR / WHICH
CACHE = RUN / "cache"

# ---- story figures (CLAHE / Otsu / CLAHE + Otsu walkthroughs) ----
# per_cat = examples per case (helped / hurt / both right / both wrong)
# tags    = which degradations to redraw; None = all of them
E.redraw_story_figures(out_dir=RUN / "stories", cache_dir=CACHE, per_cat=1, tags=None)
# E.redraw_story_figures(out_dir=RUN / "stories", cache_dir=CACHE, per_cat=2, tags=["gamma 3.0 dark"])

# ---- degradation sweep: reprint the tables and redraw the curves ----
sweep = E.load_pickle(CACHE / "sweep_results.pkl")
if sweep:
    E.print_sweep(sweep)
    E.plot_sweep(sweep, RUN / "degradation_sweep.png")

# ---- CLAHE settings sweep: reprint the table and redraw the heat maps ----
clahe = E.load_pickle(CACHE / "clahe_sweep.pkl")
if clahe:
    E.print_clahe_sweep(clahe)
    E.plot_clahe_sweep(clahe, RUN, "acc")
    E.plot_clahe_sweep(clahe, RUN, "det")

# ---- own figures: the raw saved data ----
# cache = E.load_story_cache(CACHE)   # {"gamma 3.0 dark": [record, ...], ...}
# rec = cache["gamma 3.0 dark"][0]    # rec["method"], rec["name"], rec["label"], rec["pred"],
#                                     # rec["correct"], rec["iou"], rec["landmarks"], rec["thumb"], ...
# results/<classifier>/cache/story_records.csv has the same table (without landmarks) for Excel or pandas.
