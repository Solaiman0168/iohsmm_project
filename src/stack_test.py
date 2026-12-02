"""
Step 8 (path A, light version): does the HSMM add information on top of a strong GBR?

Level 1 (already computed, all OUT-OF-FOLD for the 920 points):
    GBR prediction (sensors + trends + cycle)    ->  results/09_uncertainty_points.csv
    HSMM predictive RUL pmf                      ->  results/08_cv_fold*.joblib
Level 2 (this script): small models on [GBR prediction, cycle, HSMM summaries of the pmf],
evaluated with the SAME outer folds (train level 2 on 4 folds, predict the 5th).
Intervals: cross-conformal -- signed residuals of an inner engine-grouped 4-fold CV on the
training points, quantiles per tercile of the predicted RUL.

Caveat: level-1 predictions of one fold come from models that saw the other folds' engines
(standard in cross-validated stacking, mild leakage).   Run: python src/stack_test.py
"""
import glob, warnings
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from metrics import summarize
from calib import quantile_raw

warnings.filterwarnings("ignore")
ALPHA = 0.10

# ---------------------------------------------------------------- build the level-2 table
rows = []
for f in sorted(glob.glob("results/08_cv_fold*.joblib")):
    fd = joblib.load(f)
    for i, p in fd["points"].reset_index(drop=True).iterrows():
        pmf = fd["pmf"][i].astype(float); pmf /= pmf.sum()
        idx = np.arange(len(pmf)); m = float(idx @ pmf)
        rows.append({"fold": int(p.fold), "pid": int(i), "unit": int(p.unit), "t": int(p.t), "y": float(p.rul_true),
                     "h_mean": m, "h_std": float(np.sqrt(((idx - m) ** 2) @ pmf)),
                     "h_q10": quantile_raw(pmf, 0.1), "h_q50": quantile_raw(pmf, 0.5),
                     "h_q90": quantile_raw(pmf, 0.9)})
H = pd.DataFrame(rows)
B = pd.read_csv("results/09_uncertainty_points.csv")
C = pd.read_csv("results/08_cv_points.csv")
C["pid"] = C.groupby("fold").cumcount()
KEYS = ["fold", "pid", "unit", "t"]
D = (H.merge(B[KEYS + ["GBR+conformal (global)|pred"]], on=KEYS, validate="one_to_one")
      .merge(C[KEYS + ["crecal_q50", "crecal_lo", "crecal_hi"]], on=KEYS, validate="one_to_one"))
D = D.rename(columns={"GBR+conformal (global)|pred": "gbr"})
n = len(D); print(f"{n} points, {D.unit.nunique()} engines")
HS = ["h_mean", "h_std", "h_q10", "h_q50", "h_q90"]

SETS = {
    "L2 ridge [GBR]":                ("ridge", ["gbr"]),
    "L2 ridge [GBR, cycle]":         ("ridge", ["gbr", "t"]),
    "L2 ridge [GBR, cycle, HSMM]":   ("ridge", ["gbr", "t"] + HS),
    "L2 ridge [HSMM, cycle]":        ("ridge", ["t"] + HS),
    "L2 boosting [GBR, cycle]":      ("hgb", ["gbr", "t"]),
    "L2 boosting [GBR, cycle, HSMM]": ("hgb", ["gbr", "t"] + HS),
}


def make(kind):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=3.0))
    return HGB(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=20, l2_regularization=1.0, random_state=0)


def fit_predict_interval(kind, cols, tr, te):
    X, y = tr[cols].values, tr.y.values
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(4).split(X, y, tr.unit.values):
        oof[b] = make(kind).fit(X[a], y[a]).predict(X[b])
    res = y - oof
    m = make(kind).fit(X, y)
    pred = np.maximum(m.predict(te[cols].values), 1)
    edges = np.quantile(oof, [1 / 3, 2 / 3])
    gt, gn = np.digitize(oof, edges), np.digitize(pred, edges)
    lo, hi = np.zeros(len(te)), np.zeros(len(te))
    for g in range(3):
        r = res[gt == g]
        lo[gn == g] = pred[gn == g] + np.quantile(r, ALPHA / 2)
        hi[gn == g] = pred[gn == g] + np.quantile(r, 1 - ALPHA / 2)
    return pred, np.maximum(lo, 0), np.maximum(hi, 0)


P = {}
for name, (kind, cols) in SETS.items():
    pr, lo, hi = np.zeros(n), np.zeros(n), np.zeros(n)
    for f in sorted(D.fold.unique()):
        te, tr = np.where(D.fold == f)[0], np.where(D.fold != f)[0]
        pr[te], lo[te], hi[te] = fit_predict_interval(kind, cols, D.iloc[tr], D.iloc[te])
    P[name] = (pr, lo, hi)
P["Level 1: GBR alone"] = (D.gbr.values, None, None)
P["Level 1: HSMM cond. recalibrated"] = (D.crecal_q50.values, D.crecal_lo.values, D.crecal_hi.values)

y = D.y.values
units = D.unit.unique()
by_unit = {u: np.where(D.unit.values == u)[0] for u in units}
brng = np.random.default_rng(1)
boot = [np.concatenate([by_unit[u] for u in brng.choice(units, len(units))]) for _ in range(400)]


def winkler(lo, hi, yy):
    return (hi - lo) + (2 / ALPHA) * np.maximum(lo - yy, 0) + (2 / ALPHA) * np.maximum(yy - hi, 0)


def met(pr, lo, hi, ix):
    s = summarize(np.maximum(pr[ix], 1), y[ix])
    out = {"RMSE": s["RMSE"], "score": s["score_mean"]}
    if lo is not None:
        out.update(cov90=((y[ix] >= lo[ix]) & (y[ix] <= hi[ix])).mean(), width=(hi[ix] - lo[ix]).mean(),
                   winkler=winkler(lo[ix], hi[ix], y[ix]).mean())
    return out


allix = np.arange(n)
tab = []
for name, (pr, lo, hi) in P.items():
    m = met(pr, lo, hi, allix)
    bs = [met(pr, lo, hi, ix) for ix in boot]
    ci = lambda k: np.percentile([b[k] for b in bs], [2.5, 97.5])
    tab.append({"method": name, "RMSE": m["RMSE"], "RMSE_lo": ci("RMSE")[0], "RMSE_hi": ci("RMSE")[1],
                "score": m["score"], "cov90": m.get("cov90", np.nan), "width": m.get("width", np.nan),
                "winkler": m.get("winkler", np.nan)})
T = pd.DataFrame(tab)
pd.set_option("display.width", 200)
print("\n=== STACKING TEST (920 out-of-fold points; engine-bootstrap CI for RMSE) ===")
print(T.round(2).to_string(index=False))
T.to_csv("results/10_stack_results.csv", index=False)

print("\n=== PAIRED bootstrap: (with HSMM) minus (without HSMM); negative = HSMM information helps ===")
for a, b in [("L2 ridge [GBR, cycle, HSMM]", "L2 ridge [GBR, cycle]"),
             ("L2 boosting [GBR, cycle, HSMM]", "L2 boosting [GBR, cycle]"),
             ("L2 ridge [GBR, cycle, HSMM]", "Level 1: GBR alone")]:
    dr, dw = [], []
    for ix in boot:
        ma, mb = met(*P[a], ix), met(*P[b], ix)
        dr.append(ma["RMSE"] - mb["RMSE"])
        if "winkler" in ma and "winkler" in mb:
            dw.append(ma["winkler"] - mb["winkler"])
    f = lambda v: f"{np.mean(v):6.2f} [{np.percentile(v, 2.5):6.2f}, {np.percentile(v, 97.5):6.2f}]"
    print(f"  {a:34s} minus {b:26s} RMSE {f(dr)}" + (f"   interval score {f(dw)}" if dw else ""))