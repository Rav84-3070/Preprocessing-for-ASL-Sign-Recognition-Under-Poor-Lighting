# redraw_figures.py
# rebuilds every figure and table from results/<classifier>/cache, no mediapipe or classifier needed.
# run evaluate.py once first. to redraw the knn results change CLASSIFIER in evaluate.py.
import evaluate as E

E.draw_all()                                  # clahe sweep, degradation sweep, shade zoom, final comparison, story figures, examples

# per_cat=2 for more examples per case, tags=[...] for one degradation only
# E.redraw_story_figures(per_cat=2, tags=["shade 0.9 wide shadow"])

# your own figures start from the saved results, for example:
# final = E.load_pickle(E.CACHE_DIR / "final_results.pkl")["results"]     # final["shade_wide 0.9"]["res"]["clahe"]["det"] ...
# or open results/<classifier>/tables/*.csv
