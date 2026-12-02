"""
Path B analysis: does training the HSMM also on the 653 truncated engines help?

Both models (A = complete engines only, results/08_*, B = + censored engines, results/11_*) go through the
IDENTICAL out-of-fold pipeline: conditional recalibration (maps learned on the other folds, per tercile of the
predicted mean RUL), median point prediction, 90% interval [q05, q95].
Only folds that exist for BOTH models are used.   Run: python src/analyze_cens.py
"""
import glob, re
import numpy as np, pandas as pd, joblib
from metrics import summarize
from calib import randomized_pit, Recalibrator, quantile_raw, quantile_recal

ALPHA = 0.10


def load(prefix):
    out = {}
    for f in sorted(glob.glob(f"results/{prefix}_cv_fold*.joblib")):
        k = int(re.search(r"fold(\d+)", f).group(1))
        out[k] = joblib.load(f)
    return out


def table(folds, ks, seed=0):
    rng = np.random.default_rng(seed)
    rows, pmfs = [], []
    for k in ks:
        fd = folds[k]
        for i, p in fd["points"].reset_index(drop=True).iterrows():
            pmf = fd["pmf"][i].astype(float); pmf /= pmf.sum()
            rows.append({"fold": k, "pid": i, "unit": int(p.unit), "t": int(p.t), "y": int(p.rul_true),
                         "mean": float(np.arange(len(pmf)) @ pmf)})
            pmfs.append(pmf)
    D = pd.DataFrame(rows)
    D["pit"] = [randomized_pit(pmfs[i], D.y[i], rng) for i in range(len(D))]
    return D, pmfs


def cond_recal(D, pmfs):
    n = len(D)
    out = {k: np.zeros(n) for k in ["raw_q50", "q50", "lo", "hi"]}
    for f in sorted(D.fold.unique()):
        te, ot = np.where(D.fold.values == f)[0], np.where(D.fold.values != f)[0]
        edges = np.quantile(D["mean"].values[ot], [1 / 3, 2 / 3])
        gid = np.digitize(D["mean"].values, edges)
        recs = {g: Recalibrator(D.pit.values[ot][gid[ot] == g]) for g in range(3)}
        for i in te:
            r = recs[gid[i]]
            out["raw_q50"][i] = quantile_raw(pmfs[i], 0.5)
            out["q50"][i] = quantile_recal(pmfs[i], 0.5, r)
            out["lo"][i] = quantile_recal(pmfs[i], ALPHA / 2, r)
            out["hi"][i] = quantile_recal(pmfs[i], 1 - ALPHA / 2, r)
    return out


def winkler(lo, hi, y):
    return (hi - lo) + (2 / ALPHA) * np.maximum(lo - y, 0) + (2 / ALPHA) * np.maximum(y - hi, 0)


def met(pr, lo, hi, y):
    s = summarize(np.maximum(pr, 1), y)
    return {"RMSE": s["RMSE"], "MAE": s["MAE"], "score": s["score_mean"], "cov90": ((y >= lo) & (y <= hi)).mean(),
            "width": (hi - lo).mean(), "winkler": winkler(lo, hi, y).mean()}


A, B = load("08"), load("11")
ks = sorted(set(A) & set(B))
print(f"folds available for both models: {ks}")
assert ks, "no common folds yet"
DA, PA = table(A, ks)
DB, PB = table(B, ks)
assert (DA[["fold", "unit", "t", "y"]].values == DB[["fold", "unit", "t", "y"]].values).all(), "points differ!"
RA, RB = cond_recal(DA, PA), cond_recal(DB, PB)
y = DA.y.values

units = DA.unit.unique()
by_unit = {u: np.where(DA.unit.values == u)[0] for u in units}
brng = np.random.default_rng(1)
boot = [np.concatenate([by_unit[u] for u in brng.choice(units, len(units))]) for _ in range(400)]

named = {"A  HSMM, complete engines only": (RA, DA), "B  HSMM, + 653 censored engines": (RB, DB)}
rows = []
for nm, (R, D) in named.items():
    m = met(R["q50"], R["lo"], R["hi"], y)
    rm_raw = summarize(np.maximum(D["mean"].values, 1), y)["RMSE"]
    ci = np.percentile([met(R["q50"][ix], R["lo"][ix], R["hi"][ix], y[ix])["RMSE"] for ix in boot], [2.5, 97.5])
    rows.append({"model": nm, "RMSE raw mean": rm_raw, "RMSE (cond.recal median)": m["RMSE"],
                 "RMSE lo": ci[0], "RMSE hi": ci[1], "score": m["score"], "cov90": m["cov90"],
                 "width": m["width"], "interval score": m["winkler"]})
pd.set_option("display.width", 220)
print(f"\n=== {len(y)} out-of-fold points, {len(units)} engines ===")
print(pd.DataFrame(rows).round(2).to_string(index=False))

print("\n=== PAIRED engine-bootstrap  B minus A  (negative = censored training helps) ===")
dr, dw, ds = [], [], []
for ix in boot:
    a = met(RA["q50"][ix], RA["lo"][ix], RA["hi"][ix], y[ix]); b = met(RB["q50"][ix], RB["lo"][ix], RB["hi"][ix], y[ix])
    dr.append(b["RMSE"] - a["RMSE"]); dw.append(b["winkler"] - a["winkler"]); ds.append(b["score"] - a["score"])
f = lambda v: f"{np.mean(v):7.2f} [{np.percentile(v, 2.5):7.2f}, {np.percentile(v, 97.5):7.2f}]"
print(f"  RMSE {f(dr)}   interval score {f(dw)}   PHM score {f(ds)}")

# reference: strong supervised baseline on the same points (if available)
try:
    U = pd.read_csv("results/09_uncertainty_points.csv")
    U["pid"] = U.groupby("fold").cumcount()
    G = DA[["fold", "pid"]].merge(U[["fold", "pid", "GBR+conformal (conditional)|pred", "GBR+conformal (conditional)|lo",
                                    "GBR+conformal (conditional)|hi"]], on=["fold", "pid"], how="left")
    g = met(G.iloc[:, 2].values, G.iloc[:, 3].values, G.iloc[:, 4].values, y)
    print(f"\nreference, GBR + conformal (conditional) on the same points: RMSE {g['RMSE']:.2f}, "
          f"coverage {g['cov90']:.2f}, width {g['width']:.1f}, interval score {g['winkler']:.1f}")
except Exception as e:
    print("(GBR reference not available:", e, ")")

# conditional calibration of model B by group (should be ~0.10 / 0.50 in every group)
edges = np.quantile(DB["mean"].values, [1 / 3, 2 / 3]); gid = np.digitize(DB["mean"].values, edges)
print("\nGroup-wise coverage of the 90% interval, A vs B (low / middle / high predicted RUL):")
for nm, (R, D) in named.items():
    cg = [((y[gid == j] >= R["lo"][gid == j]) & (y[gid == j] <= R["hi"][gid == j])).mean() for j in range(3)]
    print(f"  {nm:34s} " + "  ".join(f"{c:.2f}" for c in cg))