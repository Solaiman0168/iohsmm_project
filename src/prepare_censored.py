"""
Preprocess the truncated engines (test.txt, final_test.txt) with the SAME fitted pipeline as the training data
(regime k-means, regime-wise scaler, sensor list: all learned on train engines only), causal smoothing.
Output: data/processed/censored.csv   (unit ids offset to avoid clashes: test +10000, final_test +20000)
These engines have no RUL; they are used only as right-censored sequences.   Run: python src/prepare_censored.py
"""
import yaml, joblib
import pandas as pd
from data import load_raw, smooth_causal

cfg = yaml.safe_load(open("config.yaml"))
PD, raw = cfg["data"]["processed_dir"], cfg["data"]["raw_dir"]
pre = joblib.load(f"{PD}/preproc.joblib")
rm, sc, keep = pre["regime_model"], pre["scaler"], pre["sensors"]
parts = []
for fname, off in [("test.txt", 10000), ("final_test.txt", 20000)]:
    df = load_raw(f"{raw}/{fname}")
    df["unit"] = df["unit"] + off
    df["regime"] = rm.predict(df)
    df = sc.transform(df)
    df = smooth_causal(df, keep, cfg["preprocess"]["smooth_window"])
    parts.append(df[["unit", "cycle", "regime"] + keep])
out = pd.concat(parts, ignore_index=True)
out.to_csv(f"{PD}/censored.csv", index=False)
L = out.groupby("unit").cycle.max()
print(f"censored engines: {out.unit.nunique()} | cycles: {len(out)} | length mean {L.mean():.0f}, min {L.min()}, max {L.max()}")
print("regime shares:", (out.regime.value_counts(normalize=True).sort_index().round(3)).to_dict())