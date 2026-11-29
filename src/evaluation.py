import numpy as np
import pandas as pd


def load_processed(processed_dir, name):
    return pd.read_csv(f"{processed_dir}/{name}.csv")


def make_eval_points(df, n_cuts=5, seed=0, lo=0.30, hi=0.99, min_cycle=15):
    """Mimic PHM08 test truncation: each engine is cut at a random point.
    Cut fraction ~ U(lo, hi) of the engine's life (original PHM08 test engines
    were cut at ~65% of life on average; mean of U(0.3, 0.99) = 0.645).
    Returns DataFrame [unit, t, life, rul_true]; the model may only see cycles <= t."""
    rng = np.random.default_rng(seed)
    rows = []
    for u, e in df.groupby("unit"):
        life = int(e.cycle.max())
        for _ in range(n_cuts):
            t = int(round(rng.uniform(lo, hi) * life))
            t = int(min(max(t, min_cycle), life - 1))
            rows.append((u, t, life, life - t))
    return pd.DataFrame(rows, columns=["unit", "t", "life", "rul_true"])


def evaluate(predict_fn, df, points):
    """predict_fn(engine_df_up_to_t) -> predicted RUL. Only data up to cycle t is passed."""
    preds = []
    groups = {u: e.sort_values("cycle") for u, e in df.groupby("unit")}
    for _, p in points.iterrows():
        e = groups[p.unit]
        preds.append(float(predict_fn(e[e.cycle <= p.t])))
    out = points.copy()
    out["rul_pred"] = preds
    return out