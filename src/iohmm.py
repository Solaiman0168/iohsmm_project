"""
Continuous left-right Input-Output HMM (IOHMM), after Shahin, Simon & Weber.

* N hidden states, left-right (stay or move to the next state), last state absorbing.
* One transition matrix per input value p:   A^p[i, j] = P(X_{t+1}=j | X_t=i, U_t=p)
* Emissions: Gaussian with diagonal covariance, shared by all inputs
  (the sensors are already regime-normalised in preprocessing).
* Start in state 0.
* With n_inputs = 1 this is a plain HMM, so HMM vs IOHMM differ ONLY by the input.

EM = Baum-Welch with scaled forward-backward; the transition update is done
separately for every input value (Shahin 2019/2020, adapted to Gaussian emissions).
"""
import numpy as np


def shuffle_inputs(df, seed=0, col="regime"):
    """Control experiment: permute the input sequence inside each engine."""
    rng = np.random.default_rng(seed)
    out = df.sort_values(["unit", "cycle"]).copy()
    vals = out[col].values.copy()
    for _, idx in out.groupby("unit").indices.items():
        vals[idx] = rng.permutation(vals[idx])
    out[col] = vals
    return out


class IOHMM:
    def __init__(self, sensors, n_states=4, n_inputs=6, n_iter=80, tol=1e-7,
                 var_floor=1e-3, seed=42, input_col="regime", p_min=1e-4):
        self.sensors, self.N, self.P = list(sensors), n_states, n_inputs
        self.n_iter, self.tol, self.var_floor = n_iter, tol, var_floor
        self.seed, self.input_col, self.p_min = seed, input_col, p_min

    # ------------------------------------------------------------------ data
    def _seqs(self, df):
        out = []
        for _, e in df.sort_values(["unit", "cycle"]).groupby("unit", sort=False):
            U = e[self.input_col].values.astype(int) if self.P > 1 else np.zeros(len(e), int)
            out.append((e[self.sensors].values, U))
        return out

    def _logB(self, X):
        v = self.var_
        return -0.5 * (np.log(2 * np.pi * v).sum(1)[None, :]
                       + (((X[:, None, :] - self.mu_[None]) ** 2) / v[None]).sum(2))

    # ------------------------------------------------- scaled forward / backward
    def _forward(self, X, U):
        T, N = len(X), self.N
        lb = self._logB(X)
        m = lb.max(1, keepdims=True)
        B = np.exp(lb - m)
        alpha, c = np.zeros((T, N)), np.zeros(T)
        a = self.pi_ * B[0]
        c[0] = a.sum(); alpha[0] = a / c[0]
        for t in range(1, T):
            a = (alpha[t - 1] @ self.A_[U[t - 1]]) * B[t]
            c[t] = a.sum(); alpha[t] = a / c[t]
        return alpha, c, B, float(np.log(c).sum() + m.sum())

    def _backward(self, U, B, c):
        T, N = B.shape
        beta = np.ones((T, N))
        for t in range(T - 2, -1, -1):
            beta[t] = (self.A_[U[t]] @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        return beta

    def loglik_seq(self, X, U):
        return self._forward(X, U)[3]

    def loglik_df(self, df):
        """Log-likelihood of every engine (array, in engine order)."""
        return np.array([self.loglik_seq(X, U) for X, U in self._seqs(df)])

    # ---------------------------------------------------------------------- EM
    def _estep(self, X, U, acc):
        alpha, c, B, ll = self._forward(X, U)
        beta = self._backward(U, B, c)
        gamma = alpha * beta
        acc["S0"] += gamma.sum(0)
        acc["S1"] += gamma.T @ X
        acc["S2"] += gamma.T @ (X ** 2)
        acc["occ"] += gamma.sum(0)
        W = B[1:] * beta[1:] / c[1:, None]                       # (T-1, N)
        for p in np.unique(U[:-1]):
            msk = U[:-1] == p
            acc["Xi"][p] += np.einsum("ti,ij,tj->ij", alpha[:-1][msk], self.A_[p], W[msk])
        return ll

    def _init(self, seqs):
        N, d = self.N, seqs[0][0].shape[1]
        Xall = np.vstack([x for x, _ in seqs])
        frac = np.concatenate([np.arange(1, len(x) + 1) / len(x) for x, _ in seqs])
        seg = np.minimum((frac * N).astype(int), N - 1)
        self.mu_ = np.vstack([Xall[seg == k].mean(0) for k in range(N)])
        self.var_ = np.maximum(np.vstack([Xall[seg == k].var(0) for k in range(N)]), self.var_floor)
        stay = 1 - N / np.mean([len(x) for x, _ in seqs])
        T0 = np.zeros((N, N))
        for i in range(N - 1):
            T0[i, i], T0[i, i + 1] = stay, 1 - stay
        T0[N - 1, N - 1] = 1.0
        self.A_ = np.repeat(T0[None], self.P, axis=0)             # identical start for all inputs
        self.pi_ = np.zeros(N); self.pi_[0] = 1.0

    def fit(self, train_df):
        seqs = self._seqs(train_df)
        N, d, P = self.N, seqs[0][0].shape[1], self.P
        self._init(seqs)
        self.ll_history_ = []
        for it in range(self.n_iter):
            acc = {"S0": np.zeros(N), "S1": np.zeros((N, d)), "S2": np.zeros((N, d)),
                   "occ": np.zeros(N), "Xi": np.zeros((P, N, N))}
            ll = sum(self._estep(X, U, acc) for X, U in seqs)
            self.ll_history_.append(ll)
            if it > 0 and abs(ll - self.ll_history_[-2]) < self.tol * (1 + abs(ll)):
                break
            S0 = np.maximum(acc["S0"], 1e-8)[:, None]
            self.mu_ = acc["S1"] / S0
            self.var_ = np.maximum(acc["S2"] / S0 - self.mu_ ** 2, self.var_floor)
            pooled = acc["Xi"].sum(0)
            A = np.zeros((P, N, N))
            for p in range(P):
                for i in range(N):
                    row = acc["Xi"][p][i]
                    if row.sum() < 1e-6:                          # input never seen in this state
                        row = pooled[i]
                    A[p, i] = row / row.sum()
                A[p] = self._clip(A[p])
            self.A_ = A
        self.dwell_ = acc["occ"] / len(seqs)                      # mean expected cycles per state
        self.loglik_ = float(sum(self.loglik_seq(X, U) for X, U in seqs))
        self.n_params_ = (N - 1) * P + N * d * 2
        self.bic_ = -2 * self.loglik_ + self.n_params_ * np.log(sum(len(x) for x, _ in seqs))
        return self

    def _clip(self, A):
        """keep left-right structure, avoid exact 0/1 for non-final states"""
        N = self.N
        for i in range(N - 1):
            s = np.clip(A[i, i], self.p_min, 1 - self.p_min)
            A[i, i], A[i, i + 1] = s, 1 - s
        return A

    # ------------------------------------------------------------- diagnosis
    def viterbi(self, X, U):
        T, N = len(X), self.N
        lb = self._logB(X)
        with np.errstate(divide="ignore"):
            logA = np.log(self.A_)
            logpi = np.log(self.pi_)
        delta, psi = np.zeros((T, N)), np.zeros((T, N), int)
        delta[0] = logpi + lb[0]
        for t in range(1, T):
            s = delta[t - 1][:, None] + logA[U[t - 1]]
            psi[t] = s.argmax(0)
            delta[t] = s.max(0) + lb[t]
        z = np.zeros(T, int); z[-1] = delta[-1].argmax()
        for t in range(T - 2, -1, -1):
            z[t] = psi[t + 1, z[t + 1]]
        return z

    # -------------------------------------------------------------------- RUL
    def _seq_of(self, e):
        U = e[self.input_col].values.astype(int) if self.P > 1 else np.zeros(len(e), int)
        return e[self.sensors].values, U

    def predict_rul(self, e):
        """Memoryless prognosis (Shahin's approach): expected time to reach the last state
        from the filtered state distribution + mean dwell time in the last state.
        Future inputs are unknown -> use the input frequencies seen so far (their eq. 15-16);
        the inputs are i.i.d. in this data, so A_eff = sum_p R_p A^p is exact."""
        X, U = self._seq_of(e)
        alpha = self._forward(X, U)[0][-1]
        R = np.bincount(U, minlength=self.P) / len(U)
        Aeff = np.tensordot(R, self.A_, axes=1)
        Q = Aeff[:-1, :-1]
        h = np.append(np.linalg.solve(np.eye(self.N - 1) - Q, np.ones(self.N - 1)), 0.0)
        return max(float(alpha @ h + self.dwell_[-1]), 1.0)

    def predict_rul_elapsed(self, e):
        """HMM + elapsed time: Viterbi state k, time spent in it, mean dwell times."""
        X, U = self._seq_of(e)
        z = self.viterbi(X, U)
        k = int(z[-1]); elapsed = int((z == k).sum())
        rest = float(self.dwell_[k + 1:].sum())
        return max(max(self.dwell_[k] - elapsed, 1.0) + rest, 1.0)


class ElapsedVariant:
    def __init__(self, model):
        self.model = model

    def predict_rul(self, e):
        return self.model.predict_rul_elapsed(e)