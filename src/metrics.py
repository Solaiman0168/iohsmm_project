import numpy as np

# Saxena et al. (PHM08) eq. (9): d = RUL_estimated - RUL_true
# d < 0 (early):  exp(-d/a1) - 1,   d >= 0 (late): exp(d/a2) - 1,  a1=13, a2=10
A1, A2 = 13.0, 10.0


def phm_score(pred, true, a1=A1, a2=A2):
    """PHM08 asymmetric score (SUM over all units). Lower is better."""
    d = np.asarray(pred, float) - np.asarray(true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / a1) - 1, np.exp(d / a2) - 1)))


def rmse(pred, true):
    d = np.asarray(pred, float) - np.asarray(true, float)
    return float(np.sqrt(np.mean(d ** 2)))


def mae(pred, true):
    d = np.asarray(pred, float) - np.asarray(true, float)
    return float(np.mean(np.abs(d)))


def summarize(pred, true):
    """All metrics in one dict. score_mean = score_sum / n (comparable across set sizes)."""
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    s = phm_score(pred, true)
    return {
        "n": len(true),
        "RMSE": rmse(pred, true),
        "MAE": mae(pred, true),
        "score_sum": s,
        "score_mean": s / len(true),
        "late_%": 100.0 * float(np.mean(pred > true)),
    }