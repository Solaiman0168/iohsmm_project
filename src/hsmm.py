"""
Left-right Hidden Semi-Markov Model (explicit duration) with Gaussian emissions.

Model
-----
* N hidden states, strictly left-right: s_1 -> s_2 -> ... -> s_N (no skips, no loops).
  Because there are no self-transitions, ALL temporal dynamics live in the
  duration distributions P_k(d), d = 1..D.
* A training sequence of length T starts in state 1 at cycle 1 and the segment of
  state N ends exactly at cycle T (run-to-failure data: the engine fails at T).
* Emission of cycle t in state k:  y_t ~ N(mu_k, diag(var_k)).
* Duration of state k: discretised, truncated-to-{1..D} Gaussian / Gamma / Lognormal.

Inference (log-space, vectorised over states and durations)
------------------------------------------------------------
  alpha_t(k) = P(y_1:t, segment of state k ends at t)
  beta_t(k)  = P(y_{t+1}:T | segment of state k ends at t)
  likelihood = alpha_T(N)

RUL
---
At cut time t we compute the posterior over (current state k, time already spent e).
RUL = (residual time in k) + sum of durations of the later states.
This gives a full probability mass function over RUL, not just a number.
"""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

NEG = -np.inf


# ------------------------------------------------------------------ durations
def _logpmf(family, p, D):
    """log P(d), d = 1..D, normalised over {1..D}."""
    d = np.arange(1, D + 1, dtype=float)
    if family == "gaussian":
        mu, s = p[0], np.exp(p[1])
        lp = -0.5 * ((d - mu) / s) ** 2
    elif family == "gamma":
        k, th = np.exp(p[0]), np.exp(p[1])
        lp = (k - 1.0) * np.log(d) - d / th
    elif family == "lognormal":
        mu, s = p[0], np.exp(p[1])
        lp = -np.log(d) - 0.5 * ((np.log(d) - mu) / s) ** 2
    else:
        raise ValueError(family)
    return lp - logsumexp(lp)


def _init_params(family, mean, cv):
    if family == "gaussian":
        return np.array([mean, np.log(max(cv * mean, 1.0))])
    if family == "gamma":
        k = 1.0 / cv ** 2
        return np.array([np.log(k), np.log(mean / k)])
    if family == "lognormal":
        s2 = np.log(1 + cv ** 2)
        return np.array([np.log(mean) - s2 / 2, 0.5 * np.log(s2)])
    raise ValueError(family)


def _bounds(family, D):
    if family == "gaussian":
        return [(-D, 2 * D), (np.log(0.7), np.log(2 * D))]
    if family == "gamma":
        return [(np.log(0.3), np.log(500.0)), (np.log(0.05), np.log(2000.0))]
    return [(-1.0, np.log(D) + 2.0), (np.log(0.05), np.log(3.0))]


def _fit_duration(family, w, p0, D):
    """Exact (numerical) M-step: maximise sum_d w_d log P(d) over the family.
    w[d-1] = expected number of segments with duration d.  Keeps old params if no gain."""
    if w.sum() < 1e-8:
        return p0
    f = lambda p: -float(np.dot(w, _logpmf(family, p, D)))
    res = minimize(f, p0, method="L-BFGS-B", bounds=_bounds(family, D))
    return res.x if res.fun <= f(p0) + 1e-12 else p0


# ----------------------------------------------------------------------- HSMM
class HSMM:
    def __init__(self, sensors, n_states=4, dur="gaussian", D=None, n_iter=40,
                 tol=1e-6, var_floor=1e-3, init_cv=0.4, seed=42, verbose=False):
        self.sensors, self.N, self.family = list(sensors), n_states, dur
        self.D, self.n_iter, self.tol = D, n_iter, tol
        self.var_floor, self.init_cv, self.seed, self.verbose = var_floor, init_cv, seed, verbose

    # ---------------------------------------------------------- basic pieces
    def _logB(self, X):
        v = self.var_
        return -0.5 * (np.log(2 * np.pi * v).sum(1)[None, :]
                       + (((X[:, None, :] - self.mu_[None]) ** 2) / v[None]).sum(2))

    def _cum(self, X):
        C = np.zeros((len(X) + 1, self.N))
        C[1:] = np.cumsum(self._logB(X), axis=0)
        return C

    def _set_dur(self):
        D = self.D
        self.logdur_ = np.full((self.N, D + 1), NEG)
        for k in range(self.N):
            self.logdur_[k, 1:] = _logpmf(self.family, self.dp_[k], D)
        # log survival S_k(e) = P(d >= e), e = 1..D
        self.logS_ = np.full((self.N, D + 2), NEG)
        rev = np.logaddexp.accumulate(self.logdur_[:, ::-1], axis=1)[:, ::-1]
        self.logS_[:, : D + 1] = rev
        self.logS_[:, 0] = rev[:, 1]

    # -------------------------------------------------------- forward / backward
    def _forward(self, C):
        T, N, D = len(C) - 1, self.N, self.D
        LA = np.full((T + 1, N + 1), NEG)
        LA[0, 0] = 0.0
        for t in range(1, T + 1):
            d = np.arange(1, min(t, D) + 1)
            s = t - d
            terms = self.logdur_[:, d].T + (C[t][None, :] - C[s]) + LA[s, :N]
            LA[t, 1:] = logsumexp(terms, axis=0)
        return LA

    def _backward(self, C):
        T, N, D = len(C) - 1, self.N, self.D
        LB = np.full((T + 1, N), NEG)
        LB[T, N - 1] = 0.0
        for t in range(T - 1, 0, -1):
            d = np.arange(1, min(D, T - t) + 1)
            terms = (self.logdur_[1:, d].T + (C[t + d][:, 1:] - C[t][None, 1:])
                     + LB[t + d, 1:])
            LB[t, : N - 1] = logsumexp(terms, axis=0)
        return LB

    def loglik(self, X):
        C = self._cum(X)
        return self._forward(C)[len(X), self.N]

    # ------------------------------------------------------------------ E-step
    def _estep(self, X, acc):
        T, N, D = len(X), self.N, self.D
        C = self._cum(X)
        LA, LB = self._forward(C), self._backward(C)
        LL = LA[T, N]
        if not np.isfinite(LL):
            return 0.0, False
        diff = np.zeros((T + 2, N))
        for t in range(1, T + 1):
            d = np.arange(1, min(t, D) + 1)
            s = t - d
            lx = (self.logdur_[:, d].T + (C[t][None, :] - C[s]) + LA[s, :N]
                  + LB[t][None, :] - LL)
            xi = np.exp(lx)
            acc["wdur"][:, 1: len(d) + 1] += xi.T
            diff[s + 1] += xi
            diff[t + 1] -= xi.sum(0)
        gamma = np.cumsum(diff, axis=0)[1: T + 1]            # (T, N)
        acc["S0"] += gamma.sum(0)
        acc["S1"] += gamma.T @ X
        acc["S2"] += gamma.T @ (X ** 2)
        return LL, True

    # ------------------------------------------------- right-censored sequences
    def _backward_cens(self, C):
        """LB[t,k] = log P(y_{t+1:T}, the LAST segment is still running at T | segment of state k ends at t).
        Used for engines observed only up to T (no failure seen): the final state is censored."""
        T, N, D = len(C) - 1, self.N, self.D
        LB = np.full((T + 1, N), NEG)
        for t in range(T - 1, 0, -1):
            e = T - t
            ong = (C[T, 1:] - C[t, 1:] + self.logS_[1:, e]) if e <= D else np.full(N - 1, NEG)
            d = np.arange(1, min(D, T - t) + 1)
            comp = self.logdur_[1:, d].T + (C[t + d][:, 1:] - C[t][None, 1:]) + LB[t + d, 1:]
            LB[t, : N - 1] = logsumexp(np.vstack([ong[None, :], comp]), axis=0)
        return LB

    def _loglik_cens(self, C, LB):
        T, D = len(C) - 1, self.D
        ong0 = C[T, 0] + self.logS_[0, T] if T <= D else NEG
        d = np.arange(1, min(D, T - 1) + 1)
        comp = logsumexp(self.logdur_[0, d] + C[d, 0] + LB[d, 0]) if len(d) else NEG
        return float(np.logaddexp(ong0, comp))

    def loglik_censored(self, X):
        C = self._cum(X)
        return self._loglik_cens(C, self._backward_cens(C))

    def _estep_censored(self, X, acc):
        T, N, D = len(X), self.N, self.D
        C = self._cum(X)
        LA, LB = self._forward(C), self._backward_cens(C)
        L = self._loglik_cens(C, LB)
        if not np.isfinite(L):
            return 0.0, False
        diff = np.zeros((T + 2, N))
        for t in range(1, T):                                   # completed segments
            d = np.arange(1, min(t, D) + 1)
            s = t - d
            xi = np.exp(self.logdur_[:, d].T + (C[t][None, :] - C[s]) + LA[s, :N] + LB[t][None, :] - L)
            acc["wdur"][:, 1: len(d) + 1] += xi.T
            diff[s + 1] += xi
            diff[t + 1] -= xi.sum(0)
        s = np.arange(max(0, T - D), T)                         # the running (censored) segment
        e = T - s
        W = np.exp(LA[s][:, :N] + (C[T][None, :] - C[s]) + self.logS_[:, e].T - L)
        for k in range(N):
            for i in np.nonzero(W[:, k] > 1e-12)[0]:
                ei = int(e[i])
                acc["wdur"][k, ei: D + 1] += W[i, k] * np.exp(self.logdur_[k, ei: D + 1] - self.logS_[k, ei])
        diff[s + 1] += W
        diff[T + 1] -= W.sum(0)
        gamma = np.cumsum(diff, axis=0)[1: T + 1]
        acc["S0"] += gamma.sum(0)
        acc["S1"] += gamma.T @ X
        acc["S2"] += gamma.T @ (X ** 2)
        return L, True

    # --------------------------------------------------------------------- fit
    def fit(self, train_df, censored_df=None):
        """train_df: complete run-to-failure engines.  censored_df (optional): engines observed only up to
        some cycle (failure not seen); their last state is treated as right-censored."""
        seqs = [e.sort_values("cycle")[self.sensors].values
                for _, e in train_df.groupby("unit")]
        seqs = [x for x in seqs if len(x) >= self.N]
        cens = []
        if censored_df is not None:
            cens = [e.sort_values("cycle")[self.sensors].values for _, e in censored_df.groupby("unit")]
            cens = [x for x in cens if len(x) >= 5]
        N, d = self.N, seqs[0].shape[1]
        lens = np.array([len(x) for x in seqs])
        self.D = self.D or int(lens.max())
        self.mean_life_ = float(lens.mean())
        # --- initialisation: equal life-fraction segments (same idea as the HMM baseline)
        Xall = np.vstack(seqs)
        frac = np.concatenate([(np.arange(1, L + 1) / L) for L in lens])
        seg = np.minimum((frac * N).astype(int), N - 1)
        self.mu_ = np.vstack([Xall[seg == k].mean(0) for k in range(N)])
        self.var_ = np.maximum(np.vstack([Xall[seg == k].var(0) for k in range(N)]), self.var_floor)
        self.dp_ = np.vstack([_init_params(self.family, self.mean_life_ / N, self.init_cv)
                              for _ in range(N)])
        self._set_dur()
        # --- EM
        self.ll_history_ = []
        for it in range(self.n_iter):
            acc = {"wdur": np.zeros((N, self.D + 1)), "S0": np.zeros(N),
                   "S1": np.zeros((N, d)), "S2": np.zeros((N, d))}
            ll = 0.0
            for x in seqs:
                l, ok = self._estep(x, acc)
                ll += l
            for x in cens:
                l, ok = self._estep_censored(x, acc)
                ll += l
            self.ll_history_.append(ll)
            if self.verbose:
                print(f"  iter {it:2d}  loglik {ll:,.2f}")
            if it > 0 and abs(ll - self.ll_history_[-2]) < self.tol * (1 + abs(ll)):
                break
            S0 = np.maximum(acc["S0"], 1e-8)[:, None]
            self.mu_ = acc["S1"] / S0
            self.var_ = np.maximum(acc["S2"] / S0 - self.mu_ ** 2, self.var_floor)
            for k in range(N):
                self.dp_[k] = _fit_duration(self.family, acc["wdur"][k, 1:], self.dp_[k], self.D)
            self._set_dur()
        # final log-likelihood under the final parameters
        self.loglik_ = float(sum(self.loglik(x) for x in seqs))
        n_par = N * d * 2 + N * 2
        self.n_params_ = n_par
        self.n_censored_ = len(cens)
        self.bic_ = -2 * (self.loglik_ + sum(self.loglik_censored(x) for x in cens)) + \
            n_par * np.log(sum(lens) + sum(len(x) for x in cens))
        self._build_future()
        return self

    def _build_future(self):
        """F[k] = pmf of the total duration of states k+1..N-1 (index = cycles)."""
        pm = np.exp(self.logdur_)
        F, self.F_ = np.array([1.0]), [None] * self.N
        for k in reversed(range(self.N)):
            self.F_[k] = F.copy()
            F = np.convolve(F, pm[k])

    # ------------------------------------------------------------- state info
    def mean_durations(self):
        d = np.arange(self.D + 1)
        return np.exp(self.logdur_) @ d

    # -------------------------------------------------------------------- RUL
    def rul_pmf(self, X):
        """pmf over RUL = 0,1,2,... given observations X (t, d). None if impossible."""
        T, N, D = len(X), self.N, self.D
        C = self._cum(X)
        LA = self._forward(C)
        s = np.arange(max(0, T - D), T)                      # segment started at s+1
        e = T - s                                            # time already spent (>=1)
        lw = (LA[s][:, :N] + (C[T][None, :] - C[s]) + self.logS_[:, e].T)   # (len(s), N)
        Z = logsumexp(lw)
        if not np.isfinite(Z):
            return None
        W = np.exp(lw - Z)
        out = np.zeros(N * D + 2)
        pm = self.logdur_
        for k in range(N):
            m = np.zeros(D + 1)
            for i in np.nonzero(W[:, k] > 1e-10)[0]:
                ei = int(e[i])
                q = np.exp(pm[k, ei: D + 1] - self.logS_[k, ei])   # P(d | d >= e)
                m[: len(q)] += W[i, k] * q                         # residual r = d - e
            conv = np.convolve(m, self.F_[k])
            out[: len(conv)] += conv
        return out / out.sum()

    @staticmethod
    def pmf_mean(pmf):
        return float(np.dot(np.arange(len(pmf)), pmf))

    @staticmethod
    def pmf_quantile(pmf, q):
        return float(np.searchsorted(np.cumsum(pmf), q))

    def predict_rul(self, e, stat="mean"):
        pmf = self.rul_pmf(e[self.sensors].values)
        if pmf is None:
            return max(self.mean_life_ - e.cycle.max(), 1.0)
        v = self.pmf_mean(pmf) if stat == "mean" else self.pmf_quantile(pmf, 0.5)
        return max(v, 1.0)