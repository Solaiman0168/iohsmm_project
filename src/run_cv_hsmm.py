"""
Step 6a: 5-fold engine-level cross-validation (train+val = 184 engines).
For every held-out engine: 5 random cut points; store the full HSMM RUL pmf plus
Naive / GBR / HMM+elapsed predictions at the same points.  Resumable (skips finished folds).
The test set (34 engines) is NOT used here.
"""
import os, sys, json, yaml, time, warnings
import numpy as np, pandas as pd, joblib
from evaluation import make_eval_points
from hsmm import HSMM
from baselines import NaivePredictor, GBRBaseline, LeftRightHMM, ElapsedVariant

warnings.filterwarnings("ignore")
cfg = yaml.safe_load(open("config.yaml"))
PD, E = cfg["data"]["processed_dir"], cfg["eval"]
S = json.load(open("results/03_sensor_selection.json", encoding="utf-8"))["kept"]
allf = pd.concat([pd.read_csv(f"{PD}/train.csv"), pd.read_csv(f"{PD}/val.csv")], ignore_index=True)
N = cfg["cv"]["n_states"]

units = allf.unit.unique()
rng = np.random.default_rng(cfg["seed"]); rng.shuffle(units)
folds = np.array_split(units, cfg["cv"]["k"])
os.makedirs("results", exist_ok=True)

for k, f in enumerate(folds):
    path = f"results/08_cv_fold{k}.joblib"
    if os.path.exists(path):
        print(f"fold {k}: done already"); continue
    t0 = time.time()
    te, trn = allf[allf.unit.isin(f)], allf[~allf.unit.isin(f)]
    pts = make_eval_points(te, E["n_cuts"], seed=E["seed"] + k, lo=E["cut_lo"], hi=E["cut_hi"])
    pts["fold"] = k
    hs = HSMM(S, N, "gaussian", n_iter=cfg["hsmm"]["n_iter"], seed=cfg["seed"]).fit(trn)
    naive = NaivePredictor().fit(trn)
    gbr = GBRBaseline(S, 125, True, cfg["seed"]).fit(trn)
    hmm = LeftRightHMM(S, N, "diag", None, cfg["seed"]).fit(trn); hme = ElapsedVariant(hmm)
    groups = {u: e.sort_values("cycle") for u, e in te.groupby("unit")}
    pmfs, base = [], []
    for _, p in pts.iterrows():
        e = groups[p.unit]; e = e[e.cycle <= p.t]
        pmf = hs.rul_pmf(e[S].values)
        pmfs.append(None if pmf is None else pmf.astype(np.float32))
        base.append({"naive": naive.predict_rul(e), "gbr": gbr.predict_rul(e),
                     "hmm_elapsed": hme.predict_rul(e)})
    joblib.dump({"points": pts, "pmf": pmfs, "base": pd.DataFrame(base), "D": hs.D,
                 "mean_life": hs.mean_life_, "ll_history": hs.ll_history_}, path)
    print(f"fold {k}: {len(pts)} points, {time.time()-t0:.0f}s, EM iters {len(hs.ll_history_)}")
    sys.stdout.flush()
print("ALL FOLDS DONE")