"""
Tests for the right-censored extension of src/hsmm.py.   Run:  python src/test_hsmm_cens.py
Censored engine = observed up to cycle T, failure not seen: the last visited state is still running.
"""
import itertools
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from hsmm import HSMM

ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


def make_model(N, d, D, dpar, seed=0):
    r = np.random.default_rng(seed)
    m = HSMM([f"x{i}" for i in range(d)], N, "gaussian", D=D)
    m.mu_, m.var_ = r.normal(0, 2, (N, d)), r.uniform(0.3, 1.0, (N, d))
    m.dp_ = np.array(dpar, float)
    m._set_dur()
    return m


# ------------------------------------------------------------ TEST 1: brute force
N, d, D, T = 3, 2, 5, 6
m = make_model(N, d, D, [[2.0, 0.0], [3.0, 0.0], [2.5, 0.0]])
X = np.random.default_rng(1).normal(0, 1.5, (T, d))
logB = m._logB(X)
tot = []
for k in range(N):
    for ds in itertools.product(range(1, D + 1), repeat=k):
        e = T - sum(ds)
        if not (1 <= e <= D):
            continue
        bounds = np.concatenate([[0], np.cumsum(ds), [T]]).astype(int)
        lp = sum(m.logdur_[j, ds[j]] for j in range(k))
        lp += sum(logB[bounds[j]:bounds[j + 1], j].sum() for j in range(k + 1))
        lp += m.logS_[k, e]
        tot.append(lp)
brute = logsumexp(tot)
C = m._cum(X)
check("1a. censored loglik (backward) == brute force", abs(m.loglik_censored(X) - brute) < 1e-9,
      f"({m.loglik_censored(X):.6f} vs {brute:.6f})")
LA = m._forward(C)
s = np.arange(0, T); e = T - s
Z = logsumexp(LA[s][:, :N] + (C[T][None, :] - C[s]) + m.logS_[:, e].T)
check("1b. censored loglik (forward over running segment) == brute force", abs(Z - brute) < 1e-9)

# ------------------------------------------------------------ TEST 2: posterior consistency
acc = {"wdur": np.zeros((N, D + 1)), "S0": np.zeros(N), "S1": np.zeros((N, d)), "S2": np.zeros((N, d))}
m._estep_censored(X, acc)
check("2a. state occupancy sums to T", abs(acc["S0"].sum() - T) < 1e-8, f"({acc['S0'].sum():.6f})")
rs = acc["wdur"].sum(1)
check("2b. expected number of segments per state: first = 1, non-increasing",
      abs(rs[0] - 1) < 1e-8 and np.all(np.diff(rs) <= 1e-9), f"({np.round(rs, 4)})")


# ------------------------------------------------------------ simulation helpers
def simulate(true, n_seq, rng):
    out = []
    for _ in range(n_seq):
        ds = [rng.choice(np.arange(1, true.D + 1), p=np.exp(true.logdur_[k, 1:])) for k in range(true.N)]
        z = np.repeat(np.arange(true.N), ds)
        out.append(true.mu_[z] + rng.normal(size=(len(z), true.mu_.shape[1])) * np.sqrt(true.var_[z]))
    return out


def to_df(seqs, cols, off=0):
    rows = []
    for u, X_ in enumerate(seqs):
        df = pd.DataFrame(X_, columns=cols)
        df["unit"], df["cycle"] = u + off, np.arange(1, len(X_) + 1)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


Nt, Dt, cols = 3, 140, ["x0", "x1"]
true = HSMM(cols, Nt, "gaussian", D=Dt)
true.mu_ = np.array([[0.0, 0.0], [2.0, 1.0], [4.0, 3.0]]); true.var_ = np.full((3, 2), 0.8)
true.dp_ = np.array([[50.0, np.log(10.0)], [60.0, np.log(14.0)], [30.0, np.log(6.0)]]); true._set_dur()
rng = np.random.default_rng(3)
full = simulate(true, 200, rng)
complete, rest = full[:40], full[40:]
trunc = [x[: max(8, int(rng.uniform(0.3, 0.95) * len(x)))] for x in rest]      # censored copies
cd, trd = to_df(complete, cols), to_df(trunc, cols, off=1000)

# ------------------------------------------------------------ TEST 3: EM monotone with mixed data
est = HSMM(cols, Nt, "gaussian", D=Dt, n_iter=30, tol=1e-12).fit(cd, censored_df=trd)
h = np.array(est.ll_history_)
check("3. EM log-likelihood never decreases (complete + censored data)",
      (np.diff(h) > -1e-5 * (1 + abs(h[1:]))).all(), f"({len(h)} iters, {h[0]:.0f} -> {h[-1]:.0f})")

# ------------------------------------------------------------ TEST 4: value of the censored-aware EM
true_d = np.array([50, 60, 30.0])
def dur_err(model):
    return np.abs(model.mean_durations() - true_d)

e_only = HSMM(cols, Nt, "gaussian", D=Dt, n_iter=30).fit(cd)
e_cens = est
as_complete = pd.concat([cd, to_df(trunc, cols, off=2000)], ignore_index=True)       # WRONG: pretend they ended in failure
e_naive = HSMM(cols, Nt, "gaussian", D=Dt, n_iter=30).fit(as_complete)
for nm, mm in [("40 complete only", e_only), ("40 complete + 160 censored (aware EM)", e_cens),
               ("40 complete + 160 truncated treated as complete (wrong)", e_naive)]:
    print(f"   {nm:58s} mean durations {np.round(mm.mean_durations(), 1)}  abs error {np.round(dur_err(mm), 1)}")
check("4a. censored-aware EM is clearly better than treating truncated engines as complete",
      dur_err(e_cens).sum() < 0.6 * dur_err(e_naive).sum())
check("4b. censored-aware EM recovers the true durations (each within 12%)",
      np.all(dur_err(e_cens) / true_d < 0.12))

print("\nALL TESTS PASSED" if ok_all else "\nSOME TESTS FAILED")