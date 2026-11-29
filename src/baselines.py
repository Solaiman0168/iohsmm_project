import numpy as np
import warnings
from hmmlearn.hmm import GaussianHMM
from sklearn.decomposition import PCA


class NaivePredictor:
    """RUL = (mean life in train) - (cycles so far), at least 1."""

    def fit(self, train_df):
        self.mean_life_ = train_df.groupby("unit").cycle.max().mean()
        return self

    def predict_rul(self, e):
        return max(self.mean_life_ - e.cycle.max(), 1.0)


class LeftRightHMM:
    """Left-right Gaussian HMM baseline.
    - states ordered healthy -> failed; last state is absorbing
    - means initialised from equal life-fraction segments of the train engines
    - RUL = expected time to reach last state + mean dwell time in last state
    """

    def __init__(self, sensors, n_states=4, cov="diag", n_pca=None, seed=42, n_iter=100):
        self.sensors, self.N, self.cov = sensors, n_states, cov
        self.n_pca, self.seed, self.n_iter = n_pca, seed, n_iter

    def _X(self, df):
        X = df[self.sensors].values
        return self.pca_.transform(X) if self.pca_ is not None else X

    def fit(self, train_df):
        N = self.N
        self.pca_ = None
        if self.n_pca:
            self.pca_ = PCA(self.n_pca, random_state=self.seed).fit(train_df[self.sensors].values)
        tr = train_df.sort_values(["unit", "cycle"])
        X = self._X(tr)
        lens = tr.groupby("unit", sort=False).size().values
        # --- init: life-fraction segments
        frac = (tr.cycle / tr.groupby("unit").cycle.transform("max")).values
        seg = np.minimum((frac * N).astype(int), N - 1)
        means = np.vstack([X[seg == k].mean(0) for k in range(N)])
        mean_len = lens.mean()
        stay = 1 - N / mean_len                      # ~ N states over a mean life
        T = np.zeros((N, N))
        for i in range(N - 1):
            T[i, i], T[i, i + 1] = stay, 1 - stay
        T[N - 1, N - 1] = 1.0
        start = np.zeros(N); start[0] = 1.0
        m = GaussianHMM(N, covariance_type=self.cov, n_iter=self.n_iter, tol=1e-3,
                        init_params="c", params="stmc", random_state=self.seed)
        m.startprob_, m.transmat_, m.means_ = start, T, means
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X, lens)
        self.m_ = m
        self.loglik_ = m.score(X, lens)
        self.n_params_ = self._count_params(X.shape[1])
        self.bic_ = -2 * self.loglik_ + self.n_params_ * np.log(len(X))
        # --- expected time to hit last state from each state (Q = transient block)
        Q = m.transmat_[:-1, :-1]
        h = np.linalg.solve(np.eye(N - 1) - Q, np.ones(N - 1))
        self.hit_ = np.append(h, 0.0)
        # --- mean dwell in last state, from decoded train engines
        d, s = [], 0
        for L in lens:
            z = m.predict(X[s:s + L]); s += L
            d.append(np.bincount(z, minlength=N))
        self.dwell_ = np.mean(d, axis=0)               # mean decoded dwell per state
        self.dwell_last_ = float(self.dwell_[-1])
        return self

    def _count_params(self, d):
        N = self.N
        k_cov = d if self.cov == "diag" else d * (d + 1) / 2
        return (N - 1) + N * d + N * k_cov            # N-1 free transitions + means + covs

    def predict_rul(self, e):
        X = self._X(e)
        post = self.m_.predict_proba(X)[-1]           # filtering dist. at last observed cycle
        return max(float(post @ self.hit_ + self.dwell_last_), 1.0)

    def predict_rul_elapsed(self, e):
        """Stronger HMM baseline ("HMM + elapsed time"): Viterbi-decode the prefix,
        find the current state k and how long we have been in it (elapsed), then
        RUL = max(mean_dwell_k - elapsed, 1) + sum of mean dwell of later states.
        Uses duration information heuristically; HSMM does this in a principled way."""
        X = self._X(e)
        z = self.m_.predict(X)
        k = int(z[-1])
        elapsed = int((z == k).sum())
        rest = float(self.dwell_[k + 1:].sum())
        return max(max(self.dwell_[k] - elapsed, 1.0) + rest, 1.0)


class ElapsedVariant:
    """Wrapper: same trained HMM, but predict_rul uses the elapsed-time rule."""

    def __init__(self, model):
        self.model, self.bic_ = model, model.bic_

    def predict_rul(self, e):
        return self.model.predict_rul_elapsed(e)


class GBRBaseline:
    """Reference regression baseline (NOT an HMM): gradient boosting on the current
    (smoothed, regime-normalised) sensors [+ cycle count].
    Target RUL is clipped at `cap` (piece-wise linear RUL, common in C-MAPSS work),
    because degradation starts late and early-life RUL is not predictable from sensors."""

    def __init__(self, sensors, cap=125, use_cycle=True, seed=42):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.F = list(sensors) + (["cycle"] if use_cycle else [])
        self.cap = cap
        self.m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                               random_state=seed)

    def fit(self, train_df):
        y = train_df.rul.clip(upper=self.cap) if self.cap else train_df.rul
        self.m.fit(train_df[self.F], y)
        return self

    def predict_rul(self, e):
        return max(float(self.m.predict(e[self.F].iloc[[-1]])[0]), 1.0)