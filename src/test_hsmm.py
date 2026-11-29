"""
Correctness tests for src/hsmm.py. Run:  python src/test_hsmm.py
Every test prints PASS/FAIL. Do not trust the model on real data until all pass.
"""
import itertools
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from hsmm import HSMM, _logpmf

rng = np.random.default_rng(0)
ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


def make_model(N, d, D, family="gaussian", dpar=None, seed=0):
    r = np.random.default_rng(seed)
    m = HSMM([f"x{i}" for i in range(d)], N, family, D=D)
    m.mu_ = r.normal(0, 2, (N, d))
    m.var_ = r.uniform(0.3, 1.0, (N, d))
    m.dp_ = np.array(dpar if dpar is not None else [[D / (2 * N), np.log(D / (4 * N))]] * N, float)
    m._set_dur()
    return m


# ---------------------------------------------------------------- TEST 1
# Forward likelihood == brute-force sum over ALL segmentations (tiny problem)
N, d, D, T = 3, 2, 5, 8
m = make_model(N, d, D, dpar=[[2.0, 0.0], [3.0, 0.0], [2.5, 0.0]])
X = rng.normal(0, 1.5, (T, d))
logB = m._logB(X)
tot = []
for d1 in range(1, D + 1):
    for d2 in range(1, D + 1):
        d3 = T - d1 - d2
        if 1 <= d3 <= D:
            b = [0, d1, d1 + d2, T]
            lp = sum(m.logdur_[k, dd] for k, dd in enumerate((d1, d2, d3)))
            lp += sum(logB[b[k]:b[k + 1], k].sum() for k in range(N))
            tot.append(lp)
brute = logsumexp(tot)
fwd = m.loglik(X)
check("1. forward loglik == brute-force enumeration", abs(brute - fwd) < 1e-9,
      f"(brute {brute:.6f} vs forward {fwd:.6f})")

# ---------------------------------------------------------------- TEST 2
# Backward gives the same total likelihood as forward
C = m._cum(X)
LB = m._backward(C)
dd = np.arange(1, min(D, T) + 1)
ll_b = logsumexp(m.logdur_[0, dd] + C[dd, 0] + LB[dd, 0])
check("2. backward loglik == forward loglik", abs(ll_b - fwd) < 1e-9,
      f"(backward {ll_b:.6f})")

# ---------------------------------------------------------------- TEST 3
# State occupancy gamma_t(k) sums to 1 at every time step; expected durations sum to T
acc = {"wdur": np.zeros((N, D + 1)), "S0": np.zeros(N),
       "S1": np.zeros((N, d)), "S2": np.zeros((N, d))}
m._estep(X, acc)
check("3a. sum_k occupancy = T", abs(acc["S0"].sum() - T) < 1e-8, f"({acc['S0'].sum():.6f})")
exp_len = (acc["wdur"] * np.arange(D + 1)[None]).sum()
check("3b. expected total duration = T", abs(exp_len - T) < 1e-8, f"({exp_len:.6f})")
check("3c. each state visited exactly once (sum of segment counts = 1)",
      np.allclose(acc["wdur"].sum(1), 1.0))


# ---------------------------------------------------------------- simulated data
def simulate(true, n_seq, rng):
    seqs = []
    for _ in range(n_seq):
        ds = []
        for k in range(true.N):
            p = np.exp(true.logdur_[k, 1:])
            ds.append(rng.choice(np.arange(1, true.D + 1), p=p))
        z = np.repeat(np.arange(true.N), ds)
        X = true.mu_[z] + rng.normal(size=(len(z), true.mu_.shape[1])) * np.sqrt(true.var_[z])
        seqs.append(X)
    return seqs


def to_df(seqs, cols):
    rows = []
    for u, X in enumerate(seqs):
        L = len(X)
        df = pd.DataFrame(X, columns=cols)
        df["unit"], df["cycle"], df["rul"] = u, np.arange(1, L + 1), L - np.arange(1, L + 1)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


Nt, dt, Dt = 3, 2, 140
true = HSMM(["x0", "x1"], Nt, "gaussian", D=Dt)
true.mu_ = np.array([[0.0, 0.0], [2.0, 1.0], [4.0, 3.0]])
true.var_ = np.array([[0.8, 0.8], [0.8, 0.8], [0.8, 0.8]])
true.dp_ = np.array([[50.0, np.log(10.0)], [60.0, np.log(14.0)], [30.0, np.log(6.0)]])
true._set_dur()
seqs = simulate(true, 80, np.random.default_rng(1))
df = to_df(seqs, ["x0", "x1"])

# ---------------------------------------------------------------- TEST 4
est = HSMM(["x0", "x1"], Nt, "gaussian", D=Dt, n_iter=40, tol=1e-9)
est.fit(df)
h = np.array(est.ll_history_)
inc = np.diff(h)
check("4. EM log-likelihood never decreases", (inc > -1e-4 * (1 + abs(h[1:]))).all(),
      f"(min step {inc.min():.2e}, {len(h)} iters, {h[0]:.0f} -> {h[-1]:.0f})")

# ---------------------------------------------------------------- TEST 5
# Parameter recovery
md = est.mean_durations()
print("   true mean durations:", [50, 60, 30], " learned:", np.round(md, 1))
print("   true means:\n", true.mu_, "\n   learned means:\n", np.round(est.mu_, 2))
check("5a. durations recovered (within 10%)",
      np.all(np.abs(md - np.array([50, 60, 30])) / np.array([50, 60, 30]) < 0.10))
check("5b. emission means recovered (abs err < 0.25)", np.abs(est.mu_ - true.mu_).max() < 0.25)
ll_true = sum(true.loglik(x) for x in seqs)
check("5c. learned loglik >= true-parameter loglik - small slack",
      est.loglik_ >= ll_true - 1e-3 * abs(ll_true), f"({est.loglik_:.1f} vs {ll_true:.1f})")

# ---------------------------------------------------------------- TEST 6
# RUL pmf is a proper distribution; its mean is sensible on simulated test data
test_seqs = simulate(true, 40, np.random.default_rng(2))
errs, covs = [], []
for X in test_seqs:
    L = len(X)
    t = int(rng.uniform(0.3, 0.95) * L)
    pmf = est.rul_pmf(X[:t])
    mean = est.pmf_mean(pmf)
    q05, q95 = est.pmf_quantile(pmf, 0.05), est.pmf_quantile(pmf, 0.95)
    errs.append(mean - (L - t))
    covs.append(q05 <= (L - t) <= q95)
check("6a. pmf sums to 1", abs(pmf.sum() - 1) < 1e-9)
errs = np.array(errs)
print(f"   simulated RUL error: mean {errs.mean():.2f}, RMSE {np.sqrt((errs**2).mean()):.2f}; "
      f"90% interval coverage {np.mean(covs):.2f}")
check("6b. RUL mean is nearly unbiased on data generated by the model", abs(errs.mean()) < 6)
check("6c. 90% interval coverage in [0.80, 1.00]", 0.80 <= np.mean(covs) <= 1.0)

print("\nALL TESTS PASSED" if ok_all else "\nSOME TESTS FAILED")