import os, sys, json, time, yaml, joblib
import numpy as np, pandas as pd
from evaluation import load_processed, make_eval_points
from metrics import summarize
from hsmm import HSMM

cfg = yaml.safe_load(open("config.yaml"))
PD = cfg["data"]["processed_dir"]
S = json.load(open("results/03_sensor_selection.json", encoding="utf-8"))["kept"]
train, val = load_processed(PD, "train"), load_processed(PD, "val")
E = cfg["eval"]
pts = make_eval_points(val, E["n_cuts"], seed=E["seed"], lo=E["cut_lo"], hi=E["cut_hi"])
groups = {u: e.sort_values("cycle") for u, e in val.groupby("unit")}
QS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

os.makedirs("models", exist_ok=True)
configs = [(int(a.split(":")[0]), a.split(":")[1]) for a in sys.argv[1:]] or [(4, "gaussian")]
rows = []
for N, fam in configs:
    tag = f"HSMM_N{N}_{fam}"
    t0 = time.time()
    m = HSMM(S, N, fam, n_iter=cfg["hsmm"]["n_iter"], seed=cfg["seed"]).fit(train)
    joblib.dump(m, f"models/{tag}.joblib")
    recs = []
    for _, p in pts.iterrows():
        e = groups[p.unit]; e = e[e.cycle <= p.t]
        pmf = m.rul_pmf(e[S].values)
        r = {"mean": m.pmf_mean(pmf)}
        r.update({f"q{int(q*100):02d}": m.pmf_quantile(pmf, q) for q in QS})
        recs.append(r)
    out = pd.concat([pts.reset_index(drop=True), pd.DataFrame(recs)], axis=1)
    out.to_csv(f"results/06_pred_{tag}.csv", index=False)
    mono = np.all(np.diff(m.ll_history_) > -1e-4 * (1 + np.abs(m.ll_history_[1:])))
    print(f"\n== {tag} | fit+eval {time.time()-t0:.0f}s | iters {len(m.ll_history_)} | "
          f"EM monotone: {mono} | BIC {m.bic_:,.0f}")
    print("   mean durations:", m.mean_durations().round(1))
    for stat in ["mean", "q50", "q25", "q10"]:
        r = {"model": f"{tag}[{stat}]", **summarize(np.maximum(out[stat], 1), out.rul_true), "BIC": m.bic_}
        rows.append(r)
        print("  ", {k: (round(v, 2) if k != "model" else v) for k, v in r.items() if k != "BIC"})
    pd.DataFrame(rows).to_csv("results/06_hsmm_val.csv", index=False)
    sys.stdout.flush()