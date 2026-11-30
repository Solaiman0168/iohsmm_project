"""
Does the operating regime drive degradation speed in this dataset?
(The premise behind IOHMM / IOHSMM: input conditions the transitions / durations.)
Run from the project root:  python src/check_regime_effect.py
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression

tr = pd.read_csv("data/processed/train.csv")

# 1) Is the regime sequence random (i.i.d.) or does it have temporal structure?
M = np.zeros((6, 6))
for _, e in tr.groupby("unit"):
    r = e.sort_values("cycle").regime.values
    for a, b in zip(r[:-1], r[1:]):
        M[a, b] += 1
P, marg = M / M.sum(1, keepdims=True), M.sum(0) / M.sum()
print("regime marginal:", marg.round(3))
print("max |P(next|current) - marginal| =", np.abs(P - marg).max().round(3), "(0 means i.i.d.)")

# 2) Does an engine's regime mix explain its life length?
def mix(df, frac=1.0):
    rows = []
    for _, e in df.groupby("unit"):
        e = e.sort_values("cycle"); L = len(e); h = e.iloc[: int(L * frac)]
        rows.append([L] + list(np.bincount(h.regime, minlength=6) / len(h)))
    return pd.DataFrame(rows, columns=["life"] + [f"r{i}" for i in range(6)])

for name, frac in [("whole life", 1.0), ("first half only", 0.5)]:
    D = mix(tr, frac)
    X, y = D.drop(columns=["life", "r0"]).values, D.life.values
    r2 = LinearRegression().fit(X, y).score(X, y)
    print(f"R^2 of life ~ regime mix ({name}): {r2:.3f}   "
          f"(chance level with 5 predictors, n={len(D)}: ~{5/(len(D)-1):.3f})")