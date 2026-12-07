"""
Step 9: can the 653 truncated engines (test.txt, final_test.txt) improve a strong GBR + conformal model?

Truncated engine: observed for T cycles, true life L unknown.  The truncation was proportional to the engine's own
life (T = u*L, u ~ U(0.30, 0.99), checked by simulation), so
        posterior(L | engine) is proportional to prior(L) * (1/L) * 1[T/0.99 <= L <= T/0.30] * evidence(sensors)
 prior(L)   : kernel density of the lives of the labelled TRAINING-fold engines
 evidence   : the GBR trained on labelled engines predicts the (capped) RUL at cycle T; its error is modelled by the
              residuals measured on held-out labelled calibration engines (Gaussian, per tercile of the prediction)
Pseudo-label of cycle c  =  min(Lhat - c, 125)   (Lhat = posterior mean of L).

Variants (decided BEFORE looking at results):  T-only labels (weight 0.5);  T+sensors labels with weight 0.2 / 0.5 / 1.0.
Comparison: identical 5-fold CV, identical 920 evaluation points, identical conformal calibration as
results/09 (GBR+conformal, conditional).   Run: python src/semi_supervised.py   (about 15-25 min)
"""
import glob, json, yaml, time, warnings
import numpy as np, pandas as pd, joblib
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from evaluation import make_eval_points
from metrics import summarize

warnings.filterwarnings("ignore")
cfg = yaml.safe_load(open("config.yaml"))
PD, E = cfg["data"]["processed_dir"], cfg["eval"]
S = json.load(open("results/03_sensor_selection.json", encoding="utf-8"))["kept"]
ALPHA, CAP, LAG = 0.10, 125, 10
U_LO, U_HI = 0.30, 0.99
W_MAIN, W_SENS = 0.5, (0.2, 1.0)


def add_trend(df):
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    for s in S:
        df[f"d{LAG}_{s}"] = (df[s] - df.groupby("unit")[s].shift(LAG)).fillna(0.0)
    return df


allf = add_trend(pd.concat([pd.read_csv(f"{PD}/train.csv"), pd.read_csv(f"{PD}/val.csv")], ignore_index=True))
cens = add_trend(pd.read_csv(f"{PD}/censored.csv"))
FEATS = S + [f"d{LAG}_{s}" for s in S] + ["cycle"]
KEY = allf.set_index(["unit", "cycle"], drop=False)

units = allf.unit.unique()
rng = np.random.default_rng(cfg["seed"]); rng.shuffle(units)
folds = np.array_split(units, cfg["cv"]["k"])
fold_pts = [joblib.load(f)["points"].reset_index(drop=True) for f in sorted(glob.glob("results/08_cv_fold*.joblib"))]
assert len(fold_pts) == len(folds), "run run_cv_hsmm.py first"

# last observed row of every truncated engine, and its length
last = cens.groupby("unit").tail(1).set_index("unit")
Tlen = cens.groupby("unit").cycle.max()
cens_units = cens.unit.unique()


# ------------------------------------------------------------------ posterior of the life L
def posterior_L(T, prior_fn, p_hat=None, sig=None):
    """grid posterior of L for an engine observed T cycles. p_hat/sig: GBR evidence on min(RUL, CAP)."""
    lo = max(int(np.ceil(T / U_HI)), T + 1)
    hi = min(int(np.floor(T / U_LO)), 500)
    if hi < lo:
        hi = lo + 1
    L = np.arange(lo, hi + 1)
    lp = np.log(prior_fn(L) + 1e-9) - np.log(L)
    if p_hat is not None:
        lp += norm.logpdf(p_hat, loc=np.minimum(L - T, CAP), scale=sig)
    w = np.exp(lp - lp.max()); w /= w.sum()
    mean = float((L * w).sum())
    cdf = np.cumsum(w)
    q = lambda a: float(L[min(np.searchsorted(cdf, a), len(L) - 1)])
    return mean, np.sqrt(float(((L - mean) ** 2 * w).sum())), q(0.05), q(0.95)


def make_prior(lives, bw=15.0):
    lives = np.asarray(lives, float)

    def f(L):
        return norm.pdf((np.asarray(L, float)[:, None] - lives[None, :]) / bw).mean(1) / bw
    return f


def conformal_cond(res, pred_cal, pred_new):
    edges = np.quantile(pred_cal, [1 / 3, 2 / 3])
    gc, gn = np.digitize(pred_cal, edges), np.digitize(pred_new, edges)
    lo, hi = np.zeros(len(pred_new)), np.zeros(len(pred_new))
    for g in range(3):
        r = res[gc == g]
        lo[gn == g] = pred_new[gn == g] + np.quantile(r, ALPHA / 2)
        hi[gn == g] = pred_new[gn == g] + np.quantile(r, 1 - ALPHA / 2)
    return np.maximum(lo, 0), np.maximum(hi, 0)


def X_at(units_, ts):
    return KEY.loc[list(zip(units_, ts)), FEATS].values


rows, quality = [], []
t0 = time.time()
for k, f in enumerate(folds):
    pts = fold_pts[k]
    trn_units = np.setdiff1d(units, f)
    perm = np.random.default_rng(cfg["seed"] + 100 + k).permutation(trn_units)        # same split as step 7
    n_cal = int(0.2 * len(perm)); cal_u, fit_u = perm[:n_cal], perm[n_cal:]
    fit, cal = allf[allf.unit.isin(fit_u)], allf[allf.unit.isin(cal_u)]
    cal_pts = make_eval_points(cal, 20, seed=cfg["seed"] + 200 + k, lo=E["cut_lo"], hi=E["cut_hi"])
    Xc, yc = X_at(cal_pts.unit, cal_pts.t), cal_pts.rul_true.values.astype(float)
    Xn, yn = X_at(pts.unit, pts.t), pts.rul_true.values.astype(float)
    Xf, yf = fit[FEATS].values, fit.rul.values.astype(float)
    prior = make_prior(allf[allf.unit.isin(trn_units)].groupby("unit").cycle.max().values)

    # ---- baseline GBR_0 (identical to step 7)
    g0 = HGB(max_iter=300, learning_rate=0.05, random_state=cfg["seed"]).fit(Xf, np.minimum(yf, CAP))
    pc, pn = np.maximum(g0.predict(Xc), 1), np.maximum(g0.predict(Xn), 1)
    # measurement noise of GBR_0 on the capped RUL, per tercile of the prediction (from calibration engines)
    edges = np.quantile(pc, [1 / 3, 2 / 3]); gcal = np.digitize(pc, edges)
    sig_g = np.array([np.std(np.minimum(yc, CAP)[gcal == g] - pc[gcal == g]) for g in range(3)])
    sig_of = lambda p: sig_g[np.digitize(p, edges)]

    # ---- quality of the pseudo-labels on simulated truncation of held-out LABELLED engines
    sim = make_eval_points(cal, 10, seed=cfg["seed"] + 300 + k, lo=U_LO, hi=U_HI)
    Xs = X_at(sim.unit, sim.t); ps = np.maximum(g0.predict(Xs), 1)
    for name, use in [("T only", False), ("T + sensors", True)]:
        res = [posterior_L(int(r.t), prior, ps[i] if use else None, sig_of(ps[i]) if use else None)
               for i, r in sim.iterrows()]
        Lh = np.array([r[0] for r in res]); lo_, hi_ = np.array([r[2] for r in res]), np.array([r[3] for r in res])
        quality.append({"fold": k, "labels": name, "RMSE of Lhat": np.sqrt(np.mean((Lh - sim.life.values) ** 2)),
                        "cov90 of L": np.mean((sim.life.values >= lo_) & (sim.life.values <= hi_)),
                        "n": len(sim)})

    # ---- pseudo-labels for the real truncated engines
    pl = {"T only": {}, "T + sensors": {}}
    pg = np.maximum(g0.predict(last.loc[cens_units, FEATS].values), 1)
    for i, u in enumerate(cens_units):
        T = int(Tlen[u])
        pl["T only"][u] = posterior_L(T, prior)
        pl["T + sensors"][u] = posterior_L(T, prior, pg[i], sig_of(pg[i]))
    Xp = cens[FEATS].values
    cyc = cens.cycle.values
    uu = cens.unit.values

    def fit_variant(kind, w):
        Lh = np.array([pl[kind][u][0] for u in uu])
        yp = np.minimum(Lh - cyc, CAP)
        keep = yp > 0
        X = np.vstack([Xf, Xp[keep]]); y = np.concatenate([np.minimum(yf, CAP), yp[keep]])
        sw = np.concatenate([np.ones(len(Xf)), np.full(keep.sum(), w)])
        return HGB(max_iter=300, learning_rate=0.05, random_state=cfg["seed"]).fit(X, y, sample_weight=sw)

    variants = [("GBR (labelled only)", g0)]
    variants.append((f"+ pseudo T-only (w={W_MAIN})", fit_variant("T only", W_MAIN)))
    for w in (W_SENS[0], W_MAIN, W_SENS[1]):
        variants.append((f"+ pseudo T+sensors (w={w})", fit_variant("T + sensors", w)))
    for name, m in variants:
        pcv, pnv = np.maximum(m.predict(Xc), 1), np.maximum(m.predict(Xn), 1)
        lo, hi = conformal_cond(yc - pcv, pcv, pnv)
        rows.append(pd.DataFrame({"fold": k, "pid": np.arange(len(pts)), "unit": pts.unit.values, "t": pts.t.values,
                                  "y": yn, "method": name, "pred": pnv, "lo": lo, "hi": hi}))
    print(f"fold {k} done ({time.time()-t0:.0f}s)", flush=True)

P = pd.concat(rows, ignore_index=True)
P.to_csv("results/12_semi_points.csv", index=False)
Q = pd.DataFrame(quality).groupby("labels")[["RMSE of Lhat", "cov90 of L"]].mean()
print("\n=== quality of pseudo-labels: simulated truncation of held-out LABELLED engines (true life known) ===")
print(Q.round(2).to_string())
print("   (reference: the prior alone, i.e. predicting the mean life, would give RMSE of about 46)")

# ------------------------------------------------------------------ evaluation
def winkler(lo, hi, y):
    return (hi - lo) + (2 / ALPHA) * np.maximum(lo - y, 0) + (2 / ALPHA) * np.maximum(y - hi, 0)


def met(pred, lo, hi, y):
    s = summarize(np.maximum(pred, 1), y)
    return {"RMSE": s["RMSE"], "score": s["score_mean"], "cov90": ((y >= lo) & (y <= hi)).mean(),
            "width": (hi - lo).mean(), "winkler": winkler(lo, hi, y).mean()}


names = list(dict.fromkeys(P.method))
A = {n: P[P.method == n].reset_index(drop=True) for n in names}
y = A[names[0]].y.values
un = A[names[0]].unit.values
by_unit = {u: np.where(un == u)[0] for u in np.unique(un)}
brng = np.random.default_rng(1)
boot = [np.concatenate([by_unit[u] for u in brng.choice(list(by_unit), len(by_unit))]) for _ in range(400)]
base = A[names[0]]
tab = []
for n in names:
    d = A[n]
    m = met(d.pred.values, d.lo.values, d.hi.values, y)
    dr, dw = [], []
    for ix in boot:
        a = met(d.pred.values[ix], d.lo.values[ix], d.hi.values[ix], y[ix])
        b = met(base.pred.values[ix], base.lo.values[ix], base.hi.values[ix], y[ix])
        dr.append(a["RMSE"] - b["RMSE"]); dw.append(a["winkler"] - b["winkler"])
    tab.append({"method": n, **{k: m[k] for k in ["RMSE", "score", "cov90", "width", "winkler"]},
                "dRMSE vs labelled-only": np.mean(dr), "dRMSE lo": np.percentile(dr, 2.5), "dRMSE hi": np.percentile(dr, 97.5),
                "dIntScore": np.mean(dw), "dIS lo": np.percentile(dw, 2.5), "dIS hi": np.percentile(dw, 97.5)})
T = pd.DataFrame(tab)
T.to_csv("results/12_semi_results.csv", index=False)
pd.set_option("display.width", 250)
print(f"\n=== {len(y)} out-of-fold points, {len(by_unit)} engines; paired engine-bootstrap vs 'labelled only' (negative = pseudo-data helps) ===")
print(T.round(2).to_string(index=False))