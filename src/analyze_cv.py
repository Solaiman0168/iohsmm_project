"""
Step 6b: honest (out-of-fold) comparison of
  - baselines (Naive, GBR reference, HMM + elapsed time)
  - HSMM: raw mean / median, quantile tuned on other folds, recalibrated variants,
          Bayes-optimal prediction for the PHM08 score (raw and recalibrated pmf)
Everything that is learned (quantile level, recalibration map) is learned on the OTHER
folds and applied to the held-out fold.   Run: python src/analyze_cv.py
"""
import glob, json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from metrics import summarize
from calib import (randomized_pit, Recalibrator, quantile_raw, quantile_recal,
                   score_matrix, bayes_optimal, cdf_of)

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)
files = sorted(glob.glob("results/08_cv_fold*.joblib"))
folds = [joblib.load(f) for f in files]
K = len(folds)
print(f"{K} folds loaded")

# ---------------------------------------------------------------- collect points
recs, pmfs = [], []
for fd in folds:
    for i, p in fd["points"].reset_index(drop=True).iterrows():
        pmf = fd["pmf"][i]
        if pmf is None:
            continue
        pmf = pmf.astype(float); pmf /= pmf.sum()
        b = fd["base"].iloc[i]
        recs.append({"fold": int(p.fold), "unit": int(p.unit), "t": int(p.t), "life": int(p.life),
                     "y": int(p.rul_true), "Dmax": int(fd["D"]), "naive": b.naive, "gbr": b.gbr, "hmm_elapsed": b.hmm_elapsed,
                     "mean": float(np.dot(np.arange(len(pmf)), pmf))})
        pmfs.append(pmf)
D = pd.DataFrame(recs)
n = len(D)
print(f"{n} out-of-fold evaluation points, {D.unit.nunique()} engines")
D["pit"] = [randomized_pit(pmfs[i], D.y[i], rng) for i in range(n)]
S = score_matrix(450, max(len(p) for p in pmfs))
GRID = np.round(np.arange(0.02, 0.62, 0.02), 2)


def pred_quant(idx, q, rec=None):
    if rec is None:
        return np.array([quantile_raw(pmfs[i], q) for i in idx])
    return np.array([quantile_recal(pmfs[i], q, rec) for i in idx])


def score_of(pred, y):
    return summarize(np.maximum(pred, 1), y)["score_mean"]


# ---------------------------------------------------------------- calibration of the raw pmf
levels = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
allidx = np.arange(n)
raw_freq = [(D.y.values <= pred_quant(allidx, q)).mean() for q in levels]
print("\nRAW HSMM distribution: P(true RUL <= predicted q-quantile)  [ideal = q]")
print("  " + "  ".join(f"q{int(q*100):02d}:{f:.2f}" for q, f in zip(levels, raw_freq)))
print(f"  90% interval [q05,q95] coverage (raw): "
      f"{((D.y.values >= pred_quant(allidx,0.05)) & (D.y.values <= pred_quant(allidx,0.95))).mean():.2f}")

# ---------------------------------------------------------------- nested (leave-one-fold-out) predictions
P = {k: np.zeros(n) for k in ["raw_q50", "raw_qstar", "recal_q50", "recal_qstar", "raw_bayes", "recal_bayes",
                              "raw_bayes_tr", "recal_bayes_tr", "crecal_q50", "crecal_qstar", "crecal_bayes_tr",
                              "crecal_lo", "crecal_hi", "raw_lo", "raw_hi"]}


def trunc(pmf, ymax):
    """no engine lives longer than the longest training life: cut the pmf at Dmax - t (+30 margin)"""
    q = pmf[: int(ymax) + 1]
    return q / q.sum()

chosen = {"raw": [], "recal": [], "crecal": []}
grp_freq = {g: {"n": 0, "raw10": 0, "c10": 0, "raw50": 0, "c50": 0} for g in range(3)}
c_cover = []
cfreq = {q: 0 for q in levels}
recal_freq = {q: [] for q in levels}
cover = []
for f in range(K):
    te = np.where(D.fold.values == f)[0]
    ot = np.where(D.fold.values != f)[0]
    if len(ot) == 0:
        continue
    rec = Recalibrator(D.pit.values[ot])
    # quantile level tuned on the other folds
    sc_raw = [score_of(pred_quant(ot, q), D.y.values[ot]) for q in GRID]
    sc_rec = [score_of(pred_quant(ot, q, rec), D.y.values[ot]) for q in GRID]
    qr, qc = GRID[int(np.argmin(sc_raw))], GRID[int(np.argmin(sc_rec))]
    chosen["raw"].append(qr); chosen["recal"].append(qc)
    P["raw_q50"][te] = pred_quant(te, 0.5)
    P["raw_qstar"][te] = pred_quant(te, qr)
    P["recal_q50"][te] = pred_quant(te, 0.5, rec)
    P["recal_qstar"][te] = pred_quant(te, qc, rec)
    P["raw_bayes"][te] = [bayes_optimal(pmfs[i], S) for i in te]
    P["recal_bayes"][te] = [bayes_optimal(rec.pmf(pmfs[i]), S) for i in te]
    ym = lambda i: max(D.Dmax[i] - D.t[i] + 30, 5)
    P["raw_bayes_tr"][te] = [bayes_optimal(trunc(pmfs[i], ym(i)), S) for i in te]
    P["recal_bayes_tr"][te] = [bayes_optimal(trunc(rec.pmf(pmfs[i]), ym(i)), S) for i in te]
    # ---- conditional recalibration: separate map per group of predicted mean RUL (edges from other folds)
    meanv = D["mean"].values
    edges = np.quantile(meanv[ot], [1 / 3, 2 / 3])
    gid = np.digitize(meanv, edges)
    recs_g = {g: Recalibrator(D.pit.values[ot][gid[ot] == g]) for g in range(3)}
    rc = lambda i: recs_g[gid[i]]
    sc_c = []
    for q in GRID:
        pr_ot = np.array([quantile_recal(pmfs[i], q, rc(i)) for i in ot])
        sc_c.append(score_of(pr_ot, D.y.values[ot]))
    qcc = GRID[int(np.argmin(sc_c))]; chosen["crecal"].append(qcc)
    P["crecal_q50"][te] = [quantile_recal(pmfs[i], 0.5, rc(i)) for i in te]
    P["crecal_lo"][te] = [quantile_recal(pmfs[i], 0.05, rc(i)) for i in te]
    P["crecal_hi"][te] = [quantile_recal(pmfs[i], 0.95, rc(i)) for i in te]
    P["raw_lo"][te] = [quantile_raw(pmfs[i], 0.05) for i in te]
    P["raw_hi"][te] = [quantile_raw(pmfs[i], 0.95) for i in te]
    P["crecal_qstar"][te] = [quantile_recal(pmfs[i], qcc, rc(i)) for i in te]
    P["crecal_bayes_tr"][te] = [bayes_optimal(trunc(rc(i).pmf(pmfs[i]), ym(i)), S) for i in te]
    for i in te:
        g = gid[i]; yv = D.y.values[i]
        grp_freq[g]["n"] += 1
        grp_freq[g]["raw10"] += yv <= quantile_raw(pmfs[i], 0.1)
        grp_freq[g]["c10"] += yv <= quantile_recal(pmfs[i], 0.1, rc(i))
        grp_freq[g]["raw50"] += yv <= quantile_raw(pmfs[i], 0.5)
        grp_freq[g]["c50"] += yv <= quantile_recal(pmfs[i], 0.5, rc(i))
    for q in levels:
        cfreq[q] += sum(D.y.values[i] <= quantile_recal(pmfs[i], q, rc(i)) for i in te)
    c_cover.append(sum(D.y.values[i] >= quantile_recal(pmfs[i], 0.05, rc(i)) and
                       D.y.values[i] <= quantile_recal(pmfs[i], 0.95, rc(i)) for i in te))
    for q in levels:
        recal_freq[q].append((D.y.values[te] <= pred_quant(te, q, rec)).mean() * len(te))
    lo, hi = pred_quant(te, 0.05, rec), pred_quant(te, 0.95, rec)
    cover.append(((D.y.values[te] >= lo) & (D.y.values[te] <= hi)).sum())

print("\nRECALIBRATED (map learned on other folds): P(true <= predicted q-quantile)")
print("  " + "  ".join(f"q{int(q*100):02d}:{sum(recal_freq[q])/n:.2f}" for q in levels))
print(f"  90% interval coverage (recalibrated): {sum(cover)/n:.2f}")
print("\nCONDITIONAL calibration by group of predicted RUL (low / middle / high):")
for g, nm in enumerate(["low", "middle", "high"]):
    d = grp_freq[g]
    print(f"  {nm:7s} n={d['n']:3d}  P(y<=q10): raw {d['raw10']/d['n']:.2f} -> cond.recal {d['c10']/d['n']:.2f}   "
          f"P(y<=q50): raw {d['raw50']/d['n']:.2f} -> cond.recal {d['c50']/d['n']:.2f}")
print(f"  90% interval coverage with conditional recalibration: {sum(c_cover)/n:.2f}")
print(f"quantile level chosen per fold  raw: {chosen['raw']}   recalibrated: {chosen['recal']}")

# ---------------------------------------------------------------- table with engine-bootstrap CIs
methods = {
    "Naive": D.naive.values,
    "GBR reference (cap 125)": D.gbr.values,
    "HMM + elapsed (N=4)": D.hmm_elapsed.values,
    "HSMM raw mean": D["mean"].values,
    "HSMM raw median": P["raw_q50"],
    "HSMM raw quantile (tuned on other folds)": P["raw_qstar"],
    "HSMM recalibrated median": P["recal_q50"],
    "HSMM recalibrated quantile (tuned)": P["recal_qstar"],
    "HSMM COND. recalibrated median": P["crecal_q50"],
    "HSMM COND. recalibrated quantile (tuned)": P["crecal_qstar"],
    "HSMM COND. recal., score-optimal, truncated": P["crecal_bayes_tr"],
    "HSMM raw, score-optimal, no truncation": P["raw_bayes"],
    "HSMM recal., score-optimal, no truncation": P["recal_bayes"],
    "HSMM raw, score-optimal, truncated": P["raw_bayes_tr"],
    "HSMM recal., score-optimal, truncated": P["recal_bayes_tr"],
}
units = D.unit.unique()
by_unit = {u: np.where(D.unit.values == u)[0] for u in units}
brng = np.random.default_rng(1)
boot_idx = [np.concatenate([by_unit[u] for u in brng.choice(units, len(units))]) for _ in range(400)]
rows = []
for name, pr in methods.items():
    pr = np.maximum(pr, 1)
    s = summarize(pr, D.y.values)
    bs = [summarize(pr[ix], D.y.values[ix]) for ix in boot_idx]
    ci = lambda k: np.percentile([b[k] for b in bs], [2.5, 97.5])
    rows.append({"method": name, "RMSE": s["RMSE"], "RMSE_lo": ci("RMSE")[0], "RMSE_hi": ci("RMSE")[1],
                 "MAE": s["MAE"], "score_mean": s["score_mean"],
                 "score_lo": ci("score_mean")[0], "score_hi": ci("score_mean")[1], "late_%": s["late_%"]})
R = pd.DataFrame(rows)
print("\n=== PAIRED engine-bootstrap: difference (A - B) with 95% CI; negative = A better ===")
def paired(a, b):
    a, b = np.maximum(a, 1), np.maximum(b, 1)
    d_rm, d_sc = [], []
    for ix in boot_idx:
        sa, sb = summarize(a[ix], D.y.values[ix]), summarize(b[ix], D.y.values[ix])
        d_rm.append(sa["RMSE"] - sb["RMSE"]); d_sc.append(sa["score_mean"] - sb["score_mean"])
    f = lambda v: f"{np.mean(v):7.1f} [{np.percentile(v,2.5):7.1f}, {np.percentile(v,97.5):7.1f}]"
    return f(d_rm), f(d_sc)
for an, A in [("HSMM COND. recal. median", P["crecal_q50"]), ("HSMM raw tuned-quantile", P["raw_qstar"])]:
    for nm, B in [("Naive", D.naive.values), ("HMM + elapsed", D.hmm_elapsed.values),
                  ("GBR reference", D.gbr.values), ("HSMM raw tuned-q", P["raw_qstar"])]:
        if an.startswith("HSMM raw") and nm.startswith("HSMM raw"):
            continue
        r1, r2 = paired(A, B)
        print(f"  {an:26s} minus {nm:17s} RMSE {r1}   score {r2}")
R.to_csv("results/08_cv_results.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== OUT-OF-FOLD RESULTS (184 engines, 5 random cuts each, engine-bootstrap 95% CI) ===")
print(R.round(1).to_string(index=False))
D.assign(**{k: v for k, v in P.items()}).drop(columns=[]).to_csv("results/08_cv_points.csv", index=False)

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
rec_all = [sum(recal_freq[q]) / n for q in levels]
ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="ideal")
ax[0].plot(levels, raw_freq, "o-", color="C3", label="raw HSMM")
ax[0].plot(levels, rec_all, "s--", color="C1", label="global recalibration")
ax[0].plot(levels, [cfreq[q] / n for q in levels], "^-", color="C2", label="conditional recalibration")
ax[0].set_xlabel("nominal level q"); ax[0].set_ylabel("observed P(true RUL <= q-quantile)")
ax[0].set_title("Reliability"); ax[0].legend()
ax[1].hist(D.pit, bins=10, range=(0, 1), color="C3", alpha=0.8, density=True)
ax[1].axhline(1, color="k", ls="--", lw=1); ax[1].set_xlabel("PIT value"); ax[1].set_title("PIT histogram (raw HSMM); flat = calibrated")
pr = np.maximum(P["crecal_q50"], 1)
ax[2].scatter(D.y, pr, s=6, alpha=0.4); m = max(D.y.max(), pr.max())
ax[2].plot([0, m], [0, m], "k--", lw=1)
ax[2].set_xlabel("true RUL"); ax[2].set_ylabel("predicted RUL"); ax[2].set_title("Cond. recalibrated median vs truth")
plt.tight_layout(); plt.savefig("results/08_calibration.png", dpi=140)
print("\nSaved results/08_cv_results.csv, 08_cv_points.csv, 08_calibration.png")