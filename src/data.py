import numpy as np
import pandas as pd

COLS = (["unit", "cycle", "op1", "op2", "op3"]
        + [f"s{i}" for i in range(1, 22)])   # 21টা sensor

def load_raw(path):
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, :26]
    df.columns = COLS
    return df

def add_rul(df):
    """train ডেটায় সঠিক RUL: (engine-এর শেষ cycle) - (বর্তমান cycle)"""
    last = df.groupby("unit")["cycle"].transform("max")
    df = df.copy()
    df["rul"] = last - df["cycle"]
    return df

def split_units(df, train_frac, val_frac, seed):
    """engine ধরে ভাগ। একই engine কখনো দুই ভাগে যাবে না।"""
    rng = np.random.default_rng(seed)
    units = df["unit"].unique()
    rng.shuffle(units)
    n = len(units)
    n_tr = int(n * train_frac)
    n_va = int(n * val_frac)
    tr, va, te = units[:n_tr], units[n_tr:n_tr + n_va], units[n_tr + n_va:]
    return (df[df.unit.isin(tr)], df[df.unit.isin(va)], df[df.unit.isin(te)])