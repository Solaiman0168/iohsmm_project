"""Sanity tests for calib.py. Run: python src/test_calib.py"""
import numpy as np
from calib import *
ok = True
def check(n, c, i=""):
    global ok; ok &= bool(c); print(f"[{'PASS' if c else 'FAIL'}] {n} {i}")

rng = np.random.default_rng(0)
# 1) if data come from the stated pmf, PIT ~ U(0,1)  and R ~ identity
pmf = np.exp(-0.5 * ((np.arange(300) - 100) / 20) ** 2); pmf /= pmf.sum()
ys = rng.choice(300, size=4000, p=pmf)
pit = np.array([randomized_pit(pmf, y, rng) for y in ys])
check("1a. PIT of a correct model is uniform (KS-like: max |ECDF-u| < 0.03)",
      np.abs(np.sort(pit) - (np.arange(4000) + .5) / 4000).max() < 0.03)
rec = Recalibrator(pit)
check("1b. recalibration of a correct model is ~identity", np.abs(rec.R(np.linspace(0, 1, 11)) - np.linspace(0, 1, 11)).max() < 0.03)

# 2) a model that is biased high gets corrected: truth ~ N(70,20) but model says N(100,20)
ys = np.clip(rng.normal(70, 20, 4000).round(), 0, 299).astype(int)
pit = np.array([randomized_pit(pmf, y, rng) for y in ys])
check("2a. biased-high model: PIT piles up near 0 (mean PIT < 0.25)", pit.mean() < 0.25, f"(mean {pit.mean():.2f})")
rec = Recalibrator(pit)
new = rec.pmf(pmf)
mean_new = float((np.arange(300) * new).sum())
check("2b. recalibrated pmf mean moves close to the true mean 70", abs(mean_new - 70) < 6, f"(raw 100 -> {mean_new:.1f})")
q10_raw = quantile_raw(pmf, 0.1); q10_rec = quantile_recal(pmf, 0.1, rec)
freq_raw = (ys <= q10_raw).mean(); freq_rec = (ys <= q10_rec).mean()
check("2c. P(y <= q10) is ~0.10 after recalibration (raw is far off: model biased high)",
      abs(freq_rec - 0.10) < 0.03 and freq_raw > 0.30, f"(raw {freq_raw:.3f} -> recal {freq_rec:.3f})")

# 3) Bayes-optimal prediction
S = score_matrix(250, 300)
point = np.zeros(300); point[80] = 1.0
check("3a. point-mass pmf -> optimal prediction = the value", bayes_optimal(point, S) == 80)
spread = np.exp(-0.5 * ((np.arange(300) - 100) / 25) ** 2); spread /= spread.sum()
r = bayes_optimal(spread, S)
check("3b. spread pmf -> optimal prediction is EARLY (below the mean, late errors cost more)", r < 100, f"(mean 100 -> r = {r:.0f})")
print("\nALL TESTS PASSED" if ok else "\nSOME TESTS FAILED")