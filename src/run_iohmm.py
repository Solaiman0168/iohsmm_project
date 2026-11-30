"""
Step 5b-1: does the input (operating regime) help?  HMM vs IOHMM vs IOHMM-shuffled-input.
Part A: train on train engines, evaluate on validation engines (RUL metrics + held-out loglik).
Part B: 5-fold engine-level cross-validation on train+val (more engines => more statistical power).
"""
import sys, json, yaml, warnings
import numpy as np, pandas as pd
from evaluation import make_eval_points, evaluate
from metrics import summarize
from iohmm import IOHMM, ElapsedVariant, shuffle_inputs

warnings.filterwarnings("ignore")
cfg = yaml.safe_load(open("config.yaml"))
PD, E = cfg["data"]["processed_dir"], cfg["eval"]
S = json.load(open("results/03_sensor_selection.json", encoding="utf-8"))["kept"]
train, val = pd.read_csv(f"{PD}/train.csv"), pd.read_csv(f"{PD}/val.csv")
NS = cfg["iohmm"]["n_states_list"]
se = lambda d: d.std(ddof=1) / np.sqrt(len(d))

# ---------------------------------------------------------------- Part A
pts = make_eval_points(val, E["n_cuts"], seed=E["seed"], lo=E["cut_lo"], hi=E["cut_hi"])
val_sh = shuffle_inputs(val, seed=7)
train_sh = shuffle_inputs(train, seed=7)
rows = []
print(f"PART A  (train {train.unit.nunique()} engines -> val {val.unit.nunique()} engines)")
for N in NS:
    hmm = IOHMM(S, N, 1, seed=cfg["seed"]).fit(train)
    io = IOHMM(S, N, 6, seed=cfg["seed"]).fit(train)
    sh = IOHMM(S, N, 6, seed=cfg["seed"]).fit(train_sh)
    ll_h = hmm.loglik_df(val)
    for name, mdl, vdf in [("HMM", hmm, val), ("IOHMM", io, val), ("IOHMM-shuffled", sh, val_sh)]:
        gain = mdl.loglik_df(vdf) - ll_h
        for pred, fn in [("memoryless", mdl), ("elapsed", ElapsedVariant(mdl))]:
            out = evaluate(fn.predict_rul, vdf, pts)
            r = {"N": N, "model": name, "predictor": pred, **summarize(out.rul_pred, out.rul_true),
                 "val_ll_gain_vs_HMM": gain.mean(), "gain_SE": se(gain) if name != "HMM" else 0.0,
                 "BIC": mdl.bic_}
            rows.append(r)
    sub = pd.DataFrame([r for r in rows if r["N"] == N])
    print(f"\n  N={N}")
    print(sub[["model", "predictor", "RMSE", "MAE", "score_mean", "late_%", "val_ll_gain_vs_HMM", "gain_SE"]]
          .round(2).to_string(index=False))
    sys.stdout.flush()
pd.DataFrame(rows).to_csv("results/07_iohmm_val.csv", index=False)

# ---------------------------------------------------------------- Part B
allf = pd.concat([train, val], ignore_index=True)
units = allf.unit.unique()
rng = np.random.default_rng(cfg["seed"]); rng.shuffle(units)
folds = np.array_split(units, 5)
print(f"\nPART B  5-fold CV over {len(units)} engines: held-out loglik gain per engine (nats) vs HMM")
cvrows = []
for N in cfg["iohmm"]["cv_states"]:
    g_io, g_sh = [], []
    for k, f in enumerate(folds):
        te = allf[allf.unit.isin(f)]
        trn = allf[~allf.unit.isin(f)]
        hmm = IOHMM(S, N, 1, seed=cfg["seed"]).fit(trn)
        io = IOHMM(S, N, 6, seed=cfg["seed"]).fit(trn)
        sh = IOHMM(S, N, 6, seed=cfg["seed"]).fit(shuffle_inputs(trn, seed=100 + k))
        te_sh = shuffle_inputs(te, seed=200 + k)
        g_io.append(io.loglik_df(te) - hmm.loglik_df(te))
        g_sh.append(sh.loglik_df(te_sh) - hmm.loglik_df(te_sh))
    g_io, g_sh = np.concatenate(g_io), np.concatenate(g_sh)
    for name, g in [("IOHMM (real input)", g_io), ("IOHMM-shuffled", g_sh)]:
        cvrows.append({"N": N, "model": name, "gain_per_engine": g.mean(), "SE": se(g),
                       "t": g.mean() / se(g), "frac_engines_improved": float((g > 0).mean())})
    print(pd.DataFrame([r for r in cvrows if r["N"] == N]).round(3).to_string(index=False))
    sys.stdout.flush()
pd.DataFrame(cvrows).to_csv("results/07_iohmm_cv.csv", index=False)
print("\nSaved results/07_iohmm_val.csv, results/07_iohmm_cv.csv")