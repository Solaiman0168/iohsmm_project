"""
Path B: same 5-fold CV and the SAME evaluation points as run_cv_hsmm.py, but the HSMM is trained on
  training-fold complete engines  +  the 653 truncated engines (test.txt, final_test.txt) as right-censored data.
Output: results/11_cv_fold{k}.joblib  (full RUL pmf for every point).  Resumable.
These truncated engines are different engines from train.txt (checked), so nothing leaks into the CV engines.
"""
import os, sys, json, yaml, time, warnings, glob
import numpy as np, pandas as pd, joblib
from hsmm import HSMM

warnings.filterwarnings("ignore")
cfg = yaml.safe_load(open("config.yaml"))
PD = cfg["data"]["processed_dir"]
S = json.load(open("results/03_sensor_selection.json", encoding="utf-8"))["kept"]
allf = pd.concat([pd.read_csv(f"{PD}/train.csv"), pd.read_csv(f"{PD}/val.csv")], ignore_index=True)
cens = pd.read_csv(f"{PD}/censored.csv")
N = cfg["cv"]["n_states"]

units = allf.unit.unique()
rng = np.random.default_rng(cfg["seed"]); rng.shuffle(units)
folds = np.array_split(units, cfg["cv"]["k"])
ref = sorted(glob.glob("results/08_cv_fold*.joblib"))
assert len(ref) == len(folds), "run run_cv_hsmm.py first (the evaluation points are taken from it)"

for k, f in enumerate(folds):
    path = f"results/11_cv_fold{k}.joblib"
    if os.path.exists(path):
        print(f"fold {k}: done already"); continue
    t0 = time.time()
    pts = joblib.load(ref[k])["points"].reset_index(drop=True)
    te, trn = allf[allf.unit.isin(f)], allf[~allf.unit.isin(f)]
    hs = HSMM(S, N, "gaussian", n_iter=cfg["hsmm"]["n_iter"], seed=cfg["seed"]).fit(trn, censored_df=cens)
    groups = {u: e.sort_values("cycle") for u, e in te.groupby("unit")}
    pmfs = []
    for _, p in pts.iterrows():
        e = groups[p.unit]; e = e[e.cycle <= p.t]
        pmf = hs.rul_pmf(e[S].values)
        pmfs.append(None if pmf is None else pmf.astype(np.float32))
    joblib.dump({"points": pts, "pmf": pmfs, "D": hs.D, "ll_history": hs.ll_history_,
                 "n_censored": hs.n_censored_, "mean_dur": hs.mean_durations()}, path)
    print(f"fold {k}: {len(pts)} points, {time.time()-t0:.0f}s, EM iters {len(hs.ll_history_)}, "
          f"mean durations {np.round(hs.mean_durations()[1:] if False else hs.mean_durations(), 1)}", flush=True)
print("ALL FOLDS DONE")