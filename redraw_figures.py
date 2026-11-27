"""
redraw_figures.py: redraw figures from results/cache WITHOUT rerunning MediaPipe, CLAHE or Otsu.
Run evaluate.py once first; it fills the cache. Then edit and rerun this as often as you like.
"""
import evaluate as E

# per_cat = examples per case (helped / hurt / both right / both wrong)
# tags    = which degradations to redraw; None = all of them
E.redraw_story_figures(per_cat=1, tags=None)
# E.redraw_story_figures(per_cat=2, tags=["gamma 3.0 dark"])

# ---- degradation sweep: reprint the tables and redraw the curves ----
sweep = E.load_pickle(E.CACHE_DIR / "sweep_results.pkl")
if sweep:
    E.print_sweep(sweep)
    E.plot_sweep(sweep, E.OUT_DIR / "degradation_sweep.png")

# cache = E.load_story_cache()        # {"gamma 3.0 dark": [record, ...], ...}
# rec = cache["gamma 3.0 dark"][0]    # rec["method"], rec["name"], rec["label"], rec["pred"],
#                                     # rec["correct"], rec["iou"], rec["landmarks"], rec["thumb"], ...
# results/cache/story_records.csv has the same table (without landmarks) for Excel or pandas.
