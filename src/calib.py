"""
Tools for working with a predictive RUL pmf (index = RUL in cycles).

* randomized PIT                       -> is the predictive distribution calibrated?
* PIT-based recalibration (R map)      -> corrected CDF  F'(y) = R(F(y))
* quantiles of raw / recalibrated pmf
* Bayes-optimal point prediction for the PHM08 asymmetric score
"""
import numpy as np
from metrics import A1, A2


def cdf_of(pmf):
    c = np.cumsum(pmf)
    return c / c[-1]


def randomized_pit(pmf, y, rng):
    """u = F(y-1) + V * P(Y=y), V ~ U(0,1).  Exactly U(0,1) if the pmf is right."""
    c = cdf_of(pmf)
    y = int(min(max(y, 0), len(pmf) - 1))
    lo = c[y - 1] if y > 0 else 0.0
    return lo + rng.random() * (c[y] - lo)


class Recalibrator:
    """R(p) = P(PIT <= p), estimated from out-of-sample PIT values (piecewise linear)."""

    def __init__(self, pit_values):
        s = np.sort(np.asarray(pit_values, float))
        n = len(s)
        self.x = np.concatenate([[0.0], s, [1.0]])
        self.y = np.concatenate([[0.0], (np.arange(n) + 0.5) / n, [1.0]])

    def R(self, p):
        return np.interp(p, self.x, self.y)

    def Rinv(self, q):
        return np.interp(q, self.y, self.x)

    def pmf(self, pmf):
        """recalibrated pmf: differences of R(F(y))"""
        F = self.R(cdf_of(pmf))
        out = np.diff(np.concatenate([[0.0], F]))
        out = np.clip(out, 0, None)
        return out / out.sum()


def quantile_raw(pmf, q):
    return float(np.searchsorted(cdf_of(pmf), q))


def quantile_recal(pmf, q, rec):
    """smallest y with R(F(y)) >= q   <=>   F(y) >= R^{-1}(q)"""
    return float(np.searchsorted(cdf_of(pmf), rec.Rinv(q)))


def score_matrix(r_max, m):
    """S[r-1, y] = PHM08 score of predicting r when the truth is y."""
    r = np.arange(1, r_max + 1)[:, None].astype(float)
    y = np.arange(m)[None, :].astype(float)
    d = r - y
    return np.where(d < 0, np.exp(np.minimum(-d / A1, 700)) - 1, np.exp(np.minimum(d / A2, 700)) - 1)


def bayes_optimal(pmf, S):
    """argmin_r  sum_y pmf(y) * score(r, y)"""
    m = min(S.shape[1], len(pmf))
    p = pmf[:m] / pmf[:m].sum()
    return float(np.argmin(S[:, :m] @ p) + 1)