"""
Step 7: uncertainty baselines on the SAME 920 out-of-fold points / 5 folds as the HSMM.

Strong, standard competitors (features: 14 smoothed sensors + cycle + 10-cycle trend of every sensor):
  1  GBR (RUL cap 125) + split conformal, global
  2  GBR (RUL cap 125) + split conformal, conditional (Mondrian, 3 groups of predicted RUL)
  3  Quantile GBR (q05, q50, q95), raw
  4  Quantile GBR + conformalised quantile regression (CQR), global
  5  Quantile GBR + CQR, conditional (3 groups)
  6  MLP ensemble (5 nets) + conformal, conditional
  7  MLP ensemble, raw spread  (mean +/- 1.645 std)  -> shows over-confidence
HSMM columns come from results/08_cv_points.csv (global/conditional recalibration, computed earlier).

Inside every CV fold the training engines are split 80/20 into FIT and CALIBRATION engines
(calibration points are random cuts of the calibration engines with the same cut distribution).
Run:  python src/uncertainty_baselines.py        (needs results/08_cv_fold*.joblib)
"""
import glob, json, yaml, time, warnings
import numpy as np, pandas as pd, joblib
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from evaluation import make_eval_points
from metrics import summarize

warnings.filterwarnings("ignore")
cfg = yaml.safe_load(open("config.yaml"))
PD, E = cfg["data"]["processed_dir"], cfg["eval"]
S = json.load(open("results/03_sensor_selection.json", encoding="utf-8"))["kept"]
ALPHA, CAP, LAG = 0.10, 125, 10
allf = pd.concat([pd.read_csv(f"{PD}/train.csv"), pd.read_csv(f"{PD}/val.csv")], ignore_index=True)
allf = allf.sort_values(["unit", "cycle"]).reset_index(drop=True)

# ---- features (causal: only the past of the same engine)
for s in S:
    allf[f"d{LAG}_{s}"] = (allf[s] - allf.groupby("unit")[s].shift(LAG)).fillna(0.0)
FEATS = S + [f"d{LAG}_{s}" for s in S] + ["cycle"]
KEY = allf.set_index(["unit", "cycle"], drop=False)

# ---- the same folds as run_cv_hsmm.py
units = allf.unit.unique()
rng = np.random.default_rng(cfg["seed"]); rng.shuffle(units)
folds = np.array_split(units, cfg["cv"]["k"])
fold_pts = [joblib.load(f)["points"].reset_index(drop=True) for f in sorted(glob.glob("results/08_cv_fold*.joblib"))]
assert len(fold_pts) == len(folds), "run run_cv_hsmm.py first"


def X_at(df_pts):
    return KEY.loc[list(zip(df_pts.unit, df_pts.t)), FEATS].values


def qtile(v, q):
    return float(np.quantile(v, q))


def conformal_signed(res, pred_cal, pred_new, groups):
    """interval = pred + [q_lo, q_hi] of the signed calibration residuals y - pred, per group (or global)"""
    lo, hi = np.zeros(len(pred_new)), np.zeros(len(pred_new))
    if groups is None:
        a, b = qtile(res, ALPHA / 2), qtile(res, 1 - ALPHA / 2)
        return pred_new + a, pred_new + b
    edges = np.quantile(pred_cal, [1 / 3, 2 / 3])
    gc, gn = np.digitize(pred_cal, edges), np.digitize(pred_new, edges)
    for g in range(3):
        r = res[gc == g]
        a, b = qtile(r, ALPHA / 2), qtile(r, 1 - ALPHA / 2)
        lo[gn == g], hi[gn == g] = pred_new[gn == g] + a, pred_new[gn == g] + b
    return lo, hi


def cqr(lo_c, hi_c, y_c, mid_c, lo_n, hi_n, mid_n, groups):
    score = np.maximum(lo_c - y_c, y_c - hi_c)
    k = lambda n: min(1.0, (1 - ALPHA) * (1 + 1 / n))
    if groups is None:
        Q = qtile(score, k(len(score)))
        return lo_n - Q, hi_n + Q
    edges = np.quantile(mid_c, [1 / 3, 2 / 3])
    gc, gn = np.digitize(mid_c, edges), np.digitize(mid_n, edges)
    lo, hi = lo_n.copy(), hi_n.copy()
    for g in range(3):
        Q = qtile(score[gc == g], k((gc == g).sum()))
        lo[gn == g], hi[gn == g] = lo_n[gn == g] - Q, hi_n[gn == g] + Q
    return lo, hi


rows = []
t0 = time.time()
for k, f in enumerate(folds):
    pts = fold_pts[k]
    trn_units = np.setdiff1d(units, f)
    r2 = np.random.default_rng(cfg["seed"] + 100 + k)
    perm = r2.permutation(trn_units)
    n_cal = int(0.2 * len(perm))
    cal_u, fit_u = perm[:n_cal], perm[n_cal:]
    fit, cal = allf[allf.unit.isin(fit_u)], allf[allf.unit.isin(cal_u)]
    cal_pts = make_eval_points(cal, 20, seed=cfg["seed"] + 200 + k, lo=E["cut_lo"], hi=E["cut_hi"])
    Xc, yc = X_at(cal_pts), cal_pts.rul_true.values.astype(float)
    Xn, yn = X_at(pts), pts.rul_true.values.astype(float)
    Xf, yf = fit[FEATS].values, fit.rul.values.astype(float)

    # --- GBR point model (capped target) + conformal
    gbr = HGB(max_iter=300, learning_rate=0.05, random_state=cfg["seed"]).fit(Xf, np.minimum(yf, CAP))
    pc, pn = np.maximum(gbr.predict(Xc), 1), np.maximum(gbr.predict(Xn), 1)
    lo1, hi1 = conformal_signed(yc - pc, pc, pn, None)
    lo2, hi2 = conformal_signed(yc - pc, pc, pn, 3)
    # --- quantile GBR (uncapped target)
    qm = {a: HGB(loss="quantile", quantile=a, max_iter=300, learning_rate=0.05, random_state=cfg["seed"]).fit(Xf, yf)
          for a in (ALPHA / 2, 0.5, 1 - ALPHA / 2)}
    qc = {a: m.predict(Xc) for a, m in qm.items()}
    qn = {a: m.predict(Xn) for a, m in qm.items()}
    a_lo, a_hi = ALPHA / 2, 1 - ALPHA / 2
    lo4, hi4 = cqr(qc[a_lo], qc[a_hi], yc, qc[0.5], qn[a_lo], qn[a_hi], qn[0.5], None)
    lo5, hi5 = cqr(qc[a_lo], qc[a_hi], yc, qc[0.5], qn[a_lo], qn[a_hi], qn[0.5], 3)
    # --- MLP ensemble
    sc = StandardScaler().fit(Xf)
    nets = [MLPRegressor(hidden_layer_sizes=(64, 64), early_stopping=True, max_iter=150, n_iter_no_change=8,
                         random_state=cfg["seed"] + j).fit(sc.transform(Xf), np.minimum(yf, CAP)) for j in range(5)]
    mc = np.array([n.predict(sc.transform(Xc)) for n in nets])
    mn = np.array([n.predict(sc.transform(Xn)) for n in nets])
    mu_c, mu_n, sd_n = np.maximum(mc.mean(0), 1), np.maximum(mn.mean(0), 1), mn.std(0)
    lo6, hi6 = conformal_signed(yc - mu_c, mu_c, mu_n, 3)

    out = pts[["unit", "t"]].copy(); out["fold"] = k; out["y"] = yn
    out["pid"] = np.arange(len(out))      # row order inside the fold = order of the saved HSMM pmfs
    for name, pr, lo, hi in [
        ("GBR+conformal (global)", pn, lo1, hi1),
        ("GBR+conformal (conditional)", pn, lo2, hi2),
        ("QuantileGBR raw", qn[0.5], qn[a_lo], qn[a_hi]),
        ("QuantileGBR+CQR (global)", qn[0.5], lo4, hi4),
        ("QuantileGBR+CQR (conditional)", qn[0.5], lo5, hi5),
        ("MLP-ensemble+conformal (conditional)", mu_n, lo6, hi6),
        ("MLP-ensemble raw spread", mu_n, mu_n - 1.645 * sd_n, mu_n + 1.645 * sd_n),
    ]:
        out[name + "|pred"], out[name + "|lo"], out[name + "|hi"] = pr, np.maximum(lo, 0), np.maximum(hi, 0)
    rows.append(out)
    print(f"fold {k} done ({time.time()-t0:.0f}s)", flush=True)

B = pd.concat(rows, ignore_index=True)
H = pd.read_csv("results/08_cv_points.csv")
H["pid"] = H.groupby("fold").cumcount()
M = B.merge(H[["fold", "pid", "unit", "t", "crecal_q50", "crecal_lo", "crecal_hi", "raw_q50", "raw_lo", "raw_hi", "raw_qstar"]],
            on=["fold", "pid", "unit", "t"], how="left", validate="one_to_one")
assert M.crecal_q50.notna().all() and len(M) == len(B), "points did not align with 08_cv_points.csv"
M["HSMM raw (q05/q95)|pred"], M["HSMM raw (q05/q95)|lo"], M["HSMM raw (q05/q95)|hi"] = M.raw_qstar, M.raw_lo, M.raw_hi
M["HSMM cond. recalibrated|pred"], M["HSMM cond. recalibrated|lo"], M["HSMM cond. recalibrated|hi"] = \
    M.crecal_q50, M.crecal_lo, M.crecal_hi
M.to_csv("results/09_uncertainty_points.csv", index=False)

# ------------------------------------------------------------------ evaluation
names = sorted({c.split("|")[0] for c in M.columns if "|pred" in c})
y = M.y.values
units_u = M.unit.unique()
by_unit = {u: np.where(M.unit.values == u)[0] for u in units_u}
brng = np.random.default_rng(1)
boot = [np.concatenate([by_unit[u] for u in brng.choice(units_u, len(units_u))]) for _ in range(400)]


def winkler(lo, hi, y):
    return (hi - lo) + (2 / ALPHA) * np.maximum(lo - y, 0) + (2 / ALPHA) * np.maximum(y - hi, 0)


def metrics(pred, lo, hi, y):
    s = summarize(np.maximum(pred, 1), y)
    return {"RMSE": s["RMSE"], "score": s["score_mean"], "cov90": ((y >= lo) & (y <= hi)).mean(),
            "width": (hi - lo).mean(), "winkler": winkler(lo, hi, y).mean()}


res = []
for nm in names:
    pr, lo, hi = M[nm + "|pred"].values, M[nm + "|lo"].values, M[nm + "|hi"].values
    m = metrics(pr, lo, hi, y)
    bs = [metrics(pr[ix], lo[ix], hi[ix], y[ix]) for ix in boot]
    ci = lambda key: np.percentile([b[key] for b in bs], [2.5, 97.5])
    edges = np.quantile(pr, [1 / 3, 2 / 3]); g = np.digitize(pr, edges)
    cg = [((y[g == j] >= lo[g == j]) & (y[g == j] <= hi[g == j])).mean() for j in range(3)]
    res.append({"method": nm, "RMSE": m["RMSE"], "score": m["score"], "cov90": m["cov90"],
                "cov_low": cg[0], "cov_mid": cg[1], "cov_high": cg[2], "width": m["width"],
                "winkler": m["winkler"], "winkler_lo": ci("winkler")[0], "winkler_hi": ci("winkler")[1]})
R = pd.DataFrame(res).sort_values("winkler")
R.to_csv("results/09_uncertainty_results.csv", index=False)
pd.set_option("display.width", 220)
print("\n=== UNCERTAINTY COMPARISON, 920 out-of-fold points (nominal coverage 0.90; lower Winkler/width = better) ===")
print(R.round(2).to_string(index=False))

print("\n=== PAIRED engine-bootstrap: HSMM cond. recalibrated  minus  competitor   (negative = HSMM better) ===")
a = "HSMM cond. recalibrated"
for nm in names:
    if nm == a:
        continue
    d_w, d_r = [], []
    for ix in boot:
        ma = metrics(M[a + "|pred"].values[ix], M[a + "|lo"].values[ix], M[a + "|hi"].values[ix], y[ix])
        mb = metrics(M[nm + "|pred"].values[ix], M[nm + "|lo"].values[ix], M[nm + "|hi"].values[ix], y[ix])
        d_w.append(ma["winkler"] - mb["winkler"]); d_r.append(ma["RMSE"] - mb["RMSE"])
    f = lambda v: f"{np.mean(v):7.1f} [{np.percentile(v, 2.5):7.1f},{np.percentile(v, 97.5):7.1f}]"
    print(f"  vs {nm:38s} Winkler {f(d_w)}   RMSE {f(d_r)}")