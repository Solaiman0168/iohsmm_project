"""
Correctness tests for src/iohmm.py.   Run:  python src/test_iohmm.py
The last test measures how SENSITIVE our 'does the input help?' experiment is:
if an input really drives the dynamics, can we detect it with the held-out
log-likelihood and the shuffled-input control?
"""
import itertools
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from iohmm import IOHMM, shuffle_inputs

ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


def to_df(seqs, cols):
    rows = []
    for u, (X, U) in enumerate(seqs):
        df = pd.DataFrame(X, columns=cols)
        df["regime"], df["unit"] = U, u
        df["cycle"] = np.arange(1, len(X) + 1)
        df["rul"] = len(X) - df["cycle"]
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


COLS = ["x0", "x1"]

# ----------------------------------------------------------- TEST 1: brute force
N, P, T = 3, 2, 7
rng = np.random.default_rng(0)
m = IOHMM(COLS, N, P)
m.mu_, m.var_ = rng.normal(0, 1.5, (N, 2)), rng.uniform(0.4, 1.0, (N, 2))
A1 = np.array([[0.8, 0.2, 0], [0, 0.7, 0.3], [0, 0, 1.0]])
A2 = np.array([[0.5, 0.5, 0], [0, 0.4, 0.6], [0, 0, 1.0]])
m.A_ = np.stack([A1, A2]); m.pi_ = np.array([1.0, 0, 0])
X, U = rng.normal(0, 1.5, (T, 2)), rng.integers(0, 2, T)
lb = m._logB(X)
tot = 0.0
for path in itertools.product(range(N), repeat=T):
    pr = m.pi_[path[0]] * np.exp(lb[0, path[0]])
    for t in range(1, T):
        pr *= m.A_[U[t - 1]][path[t - 1], path[t]] * np.exp(lb[t, path[t]])
    tot += pr
check("1. forward loglik == brute-force sum over all state paths",
      abs(np.log(tot) - m.loglik_seq(X, U)) < 1e-9, f"({np.log(tot):.6f} vs {m.loglik_seq(X, U):.6f})")

# ----------------------------------------------------------- TEST 2: vs hmmlearn (P=1)
h = GaussianHMM(N, covariance_type="diag")
h.startprob_, h.transmat_, h.means_ = m.pi_, A1, m.mu_
h.covars_ = m.var_
m1 = IOHMM(COLS, N, 1); m1.mu_, m1.var_, m1.A_, m1.pi_ = m.mu_, m.var_, A1[None], m.pi_
check("2. P=1 loglik == hmmlearn GaussianHMM.score",
      abs(h.score(X) - m1.loglik_seq(X, np.zeros(T, int))) < 1e-8,
      f"({h.score(X):.6f} vs {m1.loglik_seq(X, np.zeros(T, int)):.6f})")


# ----------------------------------------------------------- simulation helper
def simulate(stay, mu, var, n_seq, rng, lens=(150, 200), p_in=0.5):
    P_, N_ = len(stay), len(mu)
    A = np.zeros((P_, N_, N_))
    for p in range(P_):
        for i in range(N_ - 1):
            A[p, i, i], A[p, i, i + 1] = stay[p][i], 1 - stay[p][i]
        A[p, N_ - 1, N_ - 1] = 1.0
    seqs = []
    for _ in range(n_seq):
        L = rng.integers(*lens)
        U = (rng.random(L) > p_in).astype(int) if P_ == 2 else np.zeros(L, int)
        x, xs = 0, []
        for t in range(L):
            xs.append(x)
            x = rng.choice(N_, p=A[U[t], x])
        z = np.array(xs)
        seqs.append((mu[z] + rng.normal(size=(L, mu.shape[1])) * np.sqrt(var[z]), U))
    return seqs, A


stay_true = [[0.97, 0.95], [0.88, 0.85]]
mu_t = np.array([[0.0, 0.0], [2.0, 1.5], [4.0, 3.0]]); var_t = np.full((3, 2), 0.8)
tr_seqs, A_true = simulate(stay_true, mu_t, var_t, 100, np.random.default_rng(1))
te_seqs, _ = simulate(stay_true, mu_t, var_t, 60, np.random.default_rng(2))
tr, te = to_df(tr_seqs, COLS), to_df(te_seqs, COLS)

# ----------------------------------------------------------- TEST 3: EM monotone
io = IOHMM(COLS, 3, 2, n_iter=100, tol=1e-9).fit(tr)
hh = np.array(io.ll_history_)
check("3. EM log-likelihood never decreases", (np.diff(hh) > -1e-6 * (1 + abs(hh[1:]))).all(),
      f"({len(hh)} iters, {hh[0]:.0f} -> {hh[-1]:.0f})")

# ----------------------------------------------------------- TEST 4: recovery
est_stay = np.array([[io.A_[p, i, i] for i in range(2)] for p in range(2)])
print("   true stay probs:\n", np.array(stay_true), "\n   learned:\n", est_stay.round(3))
check("4a. per-input transition (stay) probabilities recovered (abs err < 0.025)",
      np.abs(est_stay - np.array(stay_true)).max() < 0.025)
check("4b. emission means recovered (abs err < 0.25)", np.abs(io.mu_ - mu_t).max() < 0.25)

# ----------------------------------------------------------- TEST 5: sensitivity
hmm = IOHMM(COLS, 3, 1, n_iter=100, tol=1e-9).fit(tr)
shf = IOHMM(COLS, 3, 2, n_iter=100, tol=1e-9).fit(shuffle_inputs(tr, 0))
te_sh = shuffle_inputs(te, 1)
ll_io, ll_hmm, ll_shf = io.loglik_df(te), hmm.loglik_df(te), shf.loglik_df(te_sh)
d_real = ll_io - ll_hmm
d_shuf = ll_shf - hmm.loglik_df(te_sh)
se = lambda d: d.std(ddof=1) / np.sqrt(len(d))
print(f"   held-out loglik gain per engine (nats): real input {d_real.mean():.2f} +- {se(d_real):.2f} | "
      f"shuffled input {d_shuf.mean():.2f} +- {se(d_shuf):.2f}")
check("5a. when the input DOES drive dynamics, IOHMM beats HMM clearly (gain > 3 SE)",
      d_real.mean() > 3 * se(d_real))
check("5b. shuffled-input control shows no gain (|gain| < 3 SE)", abs(d_shuf.mean()) < 3 * se(d_shuf))

print("\nALL TESTS PASSED" if ok_all else "\nSOME TESTS FAILED")