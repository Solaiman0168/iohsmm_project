import sys, yaml, json
import pandas as pd
from evaluation import load_processed, make_eval_points, evaluate
from metrics import summarize
from baselines import NaivePredictor, LeftRightHMM, ElapsedVariant, GBRBaseline

cfg = yaml.safe_load(open("config.yaml"))
PD = cfg["data"]["processed_dir"]
sensors = json.load(open("results/03_sensor_selection.json", encoding="utf-8"))["kept"]
train, val = load_processed(PD, "train"), load_processed(PD, "val")

E = cfg["eval"]
pts = make_eval_points(val, E["n_cuts"], seed=E["seed"], lo=E["cut_lo"], hi=E["cut_hi"])
print(f"VAL: {val.unit.nunique()} engines, {len(pts)} evaluation points "
      f"(mean true RUL = {pts.rul_true.mean():.1f})")

rows = []
def run(name, model):
    out = evaluate(model.predict_rul, val, pts)
    r = {"model": name, **summarize(out.rul_pred, out.rul_true)}
    if hasattr(model, "bic_"):
        r["BIC"] = model.bic_
    rows.append(r)
    out.to_csv(f"results/05_pred_{name}.csv", index=False)
    print(pd.DataFrame([r]).round(2).to_string(index=False, header=False))

run("Naive", NaivePredictor().fit(train))
run("GBR_cap125_cycle", GBRBaseline(sensors, 125, True, cfg["seed"]).fit(train))
run("GBR_cap125_nocycle", GBRBaseline(sensors, 125, False, cfg["seed"]).fit(train))
for N in cfg["baseline"]["n_states_list"]:
    for cov, npca in [("diag", None), ("full", cfg["baseline"]["n_pca"])]:
        tag = f"HMM_N{N}_{'raw14diag' if npca is None else f'pca{npca}full'}"
        hmm = LeftRightHMM(sensors, N, cov, npca, cfg["seed"]).fit(train)
        run(tag, hmm)
        run(tag.replace("HMM_", "HMMelapsed_"), ElapsedVariant(hmm))

res = pd.DataFrame(rows)
res.to_csv("results/05_baselines_val.csv", index=False)
best = res[res.model.str.startswith("HMMelapsed")].sort_values("score_mean").iloc[0]
print("\nBest HMM-family baseline on val:", best.model, "| RMSE %.1f | score_mean %.0f" % (best.RMSE, best.score_mean))
print("\n=== VALIDATION RESULTS (sorted by score_mean) ===")
print(res.sort_values("score_mean").round(2).to_string(index=False))