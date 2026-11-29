import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

COLS = (["unit", "cycle", "op1", "op2", "op3"]
        + [f"s{i}" for i in range(1, 22)])
OPS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]


def load_raw(path):
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, :26]
    df.columns = COLS
    return df


def add_rul(df):
    last = df.groupby("unit")["cycle"].transform("max")
    df = df.copy()
    df["rul"] = last - df["cycle"]
    return df


def split_units(df, train_frac, val_frac, seed):
    rng = np.random.default_rng(seed)
    units = df["unit"].unique()
    rng.shuffle(units)
    n = len(units)
    n_tr = int(n * train_frac)
    n_va = int(n * val_frac)
    tr, va, te = units[:n_tr], units[n_tr:n_tr + n_va], units[n_tr + n_va:]
    return (df[df.unit.isin(tr)], df[df.unit.isin(va)], df[df.unit.isin(te)])


# ---------- ধাপ ৩: regime ও normalization ----------

class RegimeModel:
    """Operating setting থেকে regime ID বের করে (KMeans, শুধু train থেকে fit)।"""

    def __init__(self, k=6, seed=42):
        self.k = k
        self.seed = seed

    def fit(self, df):
        X = df[OPS].values
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.km_ = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed)
        self.km_.fit((X - self.mu_) / self.sd_)
        return self

    def predict(self, df):
        return self.km_.predict((df[OPS].values - self.mu_) / self.sd_)


class RegimeScaler:
    """প্রতিটা regime-এর ভেতরে প্রতিটা sensor আলাদা করে standardize।
    mean/std শুধু train থেকে শেখা হয়।"""

    def __init__(self, sensors=SENSORS):
        self.sensors = sensors

    def fit(self, df):
        g = df.groupby("regime")[self.sensors]
        self.mean_ = g.mean()
        self.std_ = g.std().replace(0, 1.0)
        return self

    def transform(self, df):
        out = df.copy()
        m = self.mean_.loc[df["regime"]].values
        s = self.std_.loc[df["regime"]].values
        out[self.sensors] = (df[self.sensors].values - m) / s
        return out


def sensor_trend_table(df_norm, sensors=SENSORS):
    """প্রতিটা sensor-এর trend মাপা (normalize করা train ডেটায়)।
    corr_rul: RUL-এর সাথে Spearman correlation (পরম মান বড় = ভালো)
    mono: engine-ভিত্তিক গড় monotonicity (smoothing-এর পর)"""
    rows = []
    for s in sensors:
        corr = df_norm[[s, "rul"]].corr(method="spearman").iloc[0, 1]
        monos = []
        for _, e in df_norm.groupby("unit"):
            x = e[s].rolling(15, min_periods=1, center=True).mean().values
            d = np.diff(x)
            monos.append(abs((d > 0).sum() - (d < 0).sum()) / max(len(d), 1))
        rows.append((s, corr, np.mean(monos)))
    t = pd.DataFrame(rows, columns=["sensor", "corr_rul", "mono"])
    t["abs_corr"] = t["corr_rul"].abs()
    return t.sort_values("abs_corr", ascending=False).reset_index(drop=True)


def select_sensors(df_raw_train, trend_table, min_unique=15, min_abs_corr=0.20):
    """দুই নিয়মে sensor বাছাই:
    ১) raw ডেটায় min_unique-এর কম আলাদা মান => regime-নির্ভর/কম resolution => বাদ
    ২) RUL-এর সাথে |corr| কম => trend নেই => বাদ"""
    n_unique = df_raw_train[SENSORS].nunique()
    t = trend_table.set_index("sensor")
    keep, dropped = [], {}
    for s in SENSORS:
        if n_unique[s] < min_unique:
            dropped[s] = f"only {n_unique[s]} unique raw values"
        elif not (t.loc[s, "abs_corr"] >= min_abs_corr):
            dropped[s] = f"|corr|={t.loc[s, 'abs_corr']:.2f} too low"
        else:
            keep.append(s)
    return keep, dropped


def smooth_causal(df, sensors, window):
    """প্রতি engine-এ trailing moving average (শুধু অতীত মান ব্যবহার করে)।
    centered window ব্যবহার করবেন না: তাতে ভবিষ্যৎ cycle-এর তথ্য ঢুকে যায়।"""
    out = df.copy()
    out[sensors] = (df.groupby("unit")[sensors]
                      .transform(lambda x: x.rolling(window, min_periods=1).mean()))
    return out