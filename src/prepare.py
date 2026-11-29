import json, yaml, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import *

cfg = yaml.safe_load(open("config.yaml"))
P = cfg["preprocess"]

# 1) লোড ও split
df = add_rul(load_raw(f"{cfg['data']['raw_dir']}/{cfg['data']['train_file']}"))
tr, va, te = split_units(df, cfg["split"]["train_frac"],
                         cfg["split"]["val_frac"], cfg["seed"])

# 2) regime (শুধু train থেকে fit)
rm = RegimeModel(P["n_regimes"], cfg["seed"]).fit(tr)
for d in (tr, va, te):
    d["regime"] = rm.predict(d)
print("Regime counts (train):", tr.regime.value_counts().sort_index().to_dict())

# 3) regime-wise normalization (শুধু train থেকে fit)
sc = RegimeScaler().fit(tr)
tr_n, va_n, te_n = sc.transform(tr), sc.transform(va), sc.transform(te)

# 4) sensor বাছাই (শুধু train দিয়ে সিদ্ধান্ত)
tt = sensor_trend_table(tr_n)
keep, dropped = select_sensors(tr, tt, P["min_unique_values"], P["min_abs_corr"])
print("\nKept sensors (%d):" % len(keep), keep)
print("Dropped sensors (%d):" % len(dropped))
for s, why in dropped.items():
    print(f"  {s}: {why}")

# 5) causal smoothing
cols = ["unit", "cycle", "regime", "rul"] + keep
out = {}
for name, d in (("train", tr_n), ("val", va_n), ("test", te_n)):
    d = smooth_causal(d, keep, P["smooth_window"])[cols]
    d.to_csv(f"{cfg['data']['processed_dir']}/{name}.csv", index=False)
    out[name] = d
    print(f"{name}: {d.shape}, engines={d.unit.nunique()}")

joblib.dump({"regime_model": rm, "scaler": sc, "sensors": keep},
            f"{cfg['data']['processed_dir']}/preproc.joblib")
tt.to_csv("results/03_sensor_trend_table.csv", index=False)
json.dump({"kept": keep, "dropped": dropped},
          open("results/03_sensor_selection.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---- Plot: normalization-এর আগে ও পরে ----
show = [s for s in ["s2", "s4", "s11", "s12"] if s in keep]
e_raw = tr[tr.unit == tr.unit.iloc[0]]
e_nrm = out["train"][out["train"].unit == e_raw.unit.iloc[0]]
fig, axs = plt.subplots(2, len(show), figsize=(3.6 * len(show), 6), sharex=True)
for j, s in enumerate(show):
    axs[0, j].plot(e_raw.cycle, e_raw[s], lw=0.7); axs[0, j].set_title(f"{s} raw")
    axs[1, j].plot(e_nrm.cycle, e_nrm[s], lw=0.9, color="C3"); axs[1, j].set_title(f"{s} normalized+smoothed")
    axs[1, j].set_xlabel("cycle")
plt.tight_layout(); plt.savefig("results/03_before_after.png", dpi=150); plt.close()

# ---- Plot: সব রাখা sensor, RUL বনাম মান (গড় সহ) ----
n = len(keep); r = (n + 3) // 4
fig, axs = plt.subplots(r, 4, figsize=(14, 2.6 * r))
for ax, s in zip(axs.ravel(), keep):
    d = out["train"]
    ax.scatter(d.rul, d[s], s=0.3, alpha=0.2)
    ax.plot(d.groupby("rul")[s].mean(), color="r", lw=1)
    ax.set_title(s); ax.invert_xaxis()
for ax in axs.ravel()[n:]: ax.axis("off")
fig.supxlabel("RUL (axis reversed: failure at right)")
plt.tight_layout(); plt.savefig("results/04_sensors_vs_rul.png", dpi=130); plt.close()
print("\nSaved: data/processed/*.csv, preproc.joblib, results/03_*, 04_*")