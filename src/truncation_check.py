"""
Is the truncation of test.txt / final_test.txt proportional to each engine's own life?

Model: observed length T = round(u * L), u ~ U(lo, hi), L = life of the engine (population = labelled engines).
1) Estimate (lo, hi) from the 653 observed lengths T only (two-sample Kolmogorov-Smirnov distance on a grid).
2) Compare, at the same cycle, the real truncated engines with training engines truncated the same way and with
   complete training engines: number of engines still observed and a simple degradation index.

Needs data/processed/{train,val,censored}.csv.     Run: python src/truncation_check.py
Output: results/13_truncation_fit.csv, results/13_truncation_check.png
"""
import warnings
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
PD = "data/processed"
lab = pd.concat([pd.read_csv(f"{PD}/train.csv"), pd.read_csv(f"{PD}/val.csv")], ignore_index=True)
cen = pd.read_csv(f"{PD}/censored.csv")
lives = lab.groupby("unit").cycle.max().values.astype(float)
T_real = cen.groupby("unit").cycle.max().values.astype(float)
rng = np.random.default_rng(0)
MIN_T, REPS = 15, 100


def sim_T(lo, hi, reps=REPS):
    L = np.tile(lives, reps)
    return np.maximum(np.round(rng.uniform(lo, hi, len(L)) * L), MIN_T)


# ---------------------------------------------------------------- 1) estimate the range from T only
rows = []
for lo in np.arange(0.05, 0.61, 0.05):
    for hi in np.arange(0.70, 1.001, 0.05):
        rows.append({"lo": round(lo, 2), "hi": round(hi, 2), "KS": ks_2samp(T_real, sim_T(lo, hi)).statistic})
G = pd.DataFrame(rows).sort_values("KS").reset_index(drop=True)
G.to_csv("results/13_truncation_fit.csv", index=False)
mine = ks_2samp(T_real, sim_T(0.30, 0.99)).statistic
print("Estimate of the truncation range (lo, hi) from the 653 observed lengths (smaller KS = better fit):")
print(G.head(6).round(3).to_string(index=False))
print(f"\n  my working assumption U(0.30, 0.99): KS = {mine:.3f}")
ref = [("no truncation signal: u ~ U(0, 1)", 0.0, 1.0), ("cut at a fixed fraction 0.65", 0.65, 0.65)]
for name, lo, hi in ref:
    print(f"  for comparison, {name}: KS = {ks_2samp(T_real, sim_T(lo, hi)).statistic:.3f}")
best = G.iloc[0]
print(f"  best grid point: lo = {best.lo}, hi = {best.hi}")
print("  mean observed length: real %.1f | simulated U(0.30,0.99) %.1f" % (T_real.mean(), sim_T(0.30, 0.99).mean()))

# ---------------------------------------------------------------- 2) degradation at the same cycle
up, down = ["s2", "s3", "s4", "s11", "s15", "s17"], ["s7", "s12", "s20", "s21"]
for d in (lab, cen):
    d["hp"] = d[up].mean(axis=1) - d[down].mean(axis=1)
hp_lab = {u: g.sort_values("cycle").hp.values for u, g in lab.groupby("unit")}
hp_cen = [g.sort_values("cycle").hp.values for _, g in cen.groupby("unit")]
cyc = [20, 60, 100, 130, 160, 190, 220]


def at(arrs, c):
    v = [a[c - 3:c + 2].mean() for a in arrs if len(a) >= c + 2]
    return (np.mean(v) if v else np.nan), len(v)


def sim_curves(lo, hi, reps=200):
    m = {c: [] for c in cyc}; n = {c: [] for c in cyc}
    for _ in range(reps):
        arrs = []
        for a in hp_lab.values():
            T = int(round(rng.uniform(lo, hi) * len(a))); T = min(max(T, MIN_T), len(a) - 1)
            arrs.append(a[:T])
        for c in cyc:
            mm, nn = at(arrs, c); m[c].append(mm); n[c].append(nn)
    scale = len(hp_cen) / len(hp_lab)
    return {c: (np.nanmean(m[c]), np.mean(n[c]) * scale) for c in cyc}


real = {c: at(hp_cen, c) for c in cyc}
sim = sim_curves(0.30, 0.99)
sim_b = sim_curves(float(best.lo), float(best.hi))
full = {c: at(list(hp_lab.values()), c) for c in cyc}
print("\nDegradation index (higher = more degraded) and number of engines still observed (scaled to 653 engines)")
bl = f"training, cut U({best.lo},{best.hi})"
print(f"{'cycle':>6} | {'REAL truncated':>20} | {'training, cut U(.30,.99)':>26} | {bl:>30} | {'training, whole life':>20}")
for c in cyc:
    print(f"{c:6d} | {real[c][0]:8.3f} (n={real[c][1]:4d})    | {sim[c][0]:8.3f} (n~{sim[c][1]:5.0f})      | "
          f"{sim_b[c][0]:8.3f} (n~{sim_b[c][1]:5.0f})        | {full[c][0]:8.3f}")

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
xs = np.sort(T_real); ax[0].step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color="k", lw=2, label="real (653 engines)")
for (lo, hi), col, lab_ in [((0.30, 0.99), "C0", "simulated U(0.30, 0.99)"), ((best.lo, best.hi), "C1", f"best fit U({best.lo}, {best.hi})"),
                            ((0.65, 0.65), "C3", "fixed fraction 0.65")]:
    s = np.sort(sim_T(lo, hi)); ax[0].step(s, np.arange(1, len(s) + 1) / len(s), where="post", color=col, lw=1.2, label=lab_)
ax[0].set_xlabel("observed length T (cycles)"); ax[0].set_ylabel("cumulative share"); ax[0].set_title("Observed lengths"); ax[0].legend(fontsize=8)
ax[1].plot(cyc, [real[c][1] for c in cyc], "ko-", label="real truncated")
ax[1].plot(cyc, [sim[c][1] for c in cyc], "s--", color="C0", label="training, cut U(0.30, 0.99)")
ax[1].plot(cyc, [sim_b[c][1] for c in cyc], "^--", color="C1", label=f"training, cut U({best.lo}, {best.hi})")
ax[1].plot(cyc, [len(hp_cen)] * len(cyc), ":", color="gray", label="no truncation (all 653)")
ax[1].set_xlabel("cycle"); ax[1].set_ylabel("engines still observed"); ax[1].set_title("Engines observed at each cycle"); ax[1].legend(fontsize=8)
ax[2].plot(cyc, [real[c][0] for c in cyc], "ko-", label="real truncated")
ax[2].plot(cyc, [sim[c][0] for c in cyc], "s--", color="C0", label="training, cut U(0.30, 0.99)")
ax[2].plot(cyc, [sim_b[c][0] for c in cyc], "^--", color="C1", label=f"training, cut U({best.lo}, {best.hi})")
ax[2].plot(cyc, [full[c][0] for c in cyc], "v-", color="C3", label="training, whole life")
ax[2].set_xlabel("cycle"); ax[2].set_ylabel("degradation index"); ax[2].set_title("Degradation at the same cycle"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig("results/13_truncation_check.png", dpi=140)
print("\nSaved results/13_truncation_fit.csv and results/13_truncation_check.png")