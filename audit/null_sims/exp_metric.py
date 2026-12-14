"""Metric-validity experiments for R = 1 - H/Hmax.
Run: python3 -I exp_metric.py  (from this directory, or pass path)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rigidity import rigidity, rigidity_1d

rng = np.random.default_rng(0)
NT = 400  # trials


def colored(n, beta):
    """1/f^beta noise via spectral shaping."""
    w = rng.standard_normal(n)
    F = np.fft.rfft(w)
    f = np.arange(len(F)); f[0] = 1
    F = F / f ** (beta / 2)
    F[0] = 0
    return np.fft.irfft(F, n)


def stat(fn, n, ws):
    v = [rigidity_1d(fn(n), ws) for _ in range(NT)]
    return np.mean(v), np.std(v)

print("=" * 70)
print("(a) R vs sequence length, README formula (no window) and code (window=5)")
print("=" * 70)
gens = {
    "white(0-mean)": lambda n: rng.standard_normal(n),
    "white+offset(mu=1sd)": lambda n: rng.standard_normal(n) + 1.0,
    "1/f (pink)": lambda n: colored(n, 1.0),
    "random walk": lambda n: np.cumsum(rng.standard_normal(n)),
}
print(f"{'signal':24s} " + " ".join(f"N={n:<5d}" for n in [3, 4, 5, 8, 16, 32, 64, 128, 512]))
for ws_name, ws in [("README/full", None), ("code ws=5", 5)]:
    print(f"-- {ws_name}")
    for name, g in gens.items():
        row = []
        for n in [3, 4, 5, 8, 16, 32, 64, 128, 512]:
            m, s = stat(g, n, ws)
            row.append(f"{m:.3f}  ")
        print(f"{name:24s} " + " ".join(row))

print()
print("Effective number of FFT bins with window=5: rfft(5) ->", len(np.fft.rfft(np.zeros(5))),
      "bins; Hmax=ln3=%.4f" % np.log(3))
for n in range(1, 7):
    print(f"  seq_len={n}: eff_window={min(n,5)} n_bins={min(n,5)//2+1} Hmax={np.log(min(n,5)//2+1):.3f}")

print()
print("=" * 70)
print("(b1) DC / mean offset: signal = mu + N(0,1) over last 5 tokens")
print("=" * 70)
for mu in [0, 0.25, 0.5, 1, 2, 3, 5, 10, 20]:
    v = [rigidity_1d(mu + rng.standard_normal(5), 5) for _ in range(NT)]
    print(f"  mu/sigma={mu:5.2f}  R mean={np.mean(v):.3f} sd={np.std(v):.3f}")

print("  -> what offset/fluctuation ratio gives R=0.98? (solve numerically)")
for mu in [8, 10, 12, 15, 20, 30]:
    v = [rigidity_1d(mu + rng.standard_normal(5), 5) for _ in range(NT)]
    print(f"     mu/sigma={mu:3d}: R={np.mean(v):.4f}")
print("  Constant signal (head output ~ constant, e.g. attending to BOS sink): R =",
      rigidity_1d(np.ones(5) * 3.0 + 1e-6 * rng.standard_normal(5), 5))

print()
print("=" * 70)
print("(b2) Residual-stream simulation with massive-activation channels")
print("=" * 70)
d = 3072


def make_resid(L, outlier_val=0.0, outlier_jitter=0.0, bos_massive=0.0, base_mean=0.0):
    x = rng.standard_normal((L, d)) + base_mean
    # persistent outlier channel(s) (present on all non-BOS tokens), as in Llama residual streams
    x[:, 1000] += outlier_val + outlier_jitter * rng.standard_normal(L)
    # BOS massive activation (Sun et al. 2024): huge value in a couple of dims at position 0
    x[0, 2000] += bos_massive
    x[0, 2001] -= 0.3 * bos_massive
    return x

print("Hidden-dim mean of 3072 iid N(0,1) dims has sd 1/sqrt(3072)=%.4f; one channel of value v adds v/3072." % (1/np.sqrt(d)))
for ov, oj in [(0, 0), (20, 0), (50, 0), (100, 0), (100, 20), (200, 0), (400, 0)]:
    v = [rigidity(make_resid(30, ov, oj), 5) for _ in range(200)]
    print(f"  single persistent channel value={ov:4d} jitter={oj:3d}: R(code)={np.mean(v):.3f} +- {np.std(v):.3f}")
print("  Same residual, single outlier channel=100, then that one channel zeroed:")
rs, rs0 = [], []
for _ in range(200):
    x = make_resid(30, 100, 0)
    rs.append(rigidity(x, 5)); x2 = x.copy(); x2[:, 1000] = 0; rs0.append(rigidity(x2, 5))
print(f"     with channel R={np.mean(rs):.3f}; channel removed R={np.mean(rs0):.3f}  (1 of 3072 dims controls R)")

print()
print("  BOS massive activation (value 2000) when the prompt is short enough that BOS is inside the 5-token window:")
for L in [3, 4, 5, 6, 8, 20]:
    v = [rigidity(make_resid(L, 50, 0, bos_massive=2000), 5) for _ in range(200)]
    v0 = [rigidity(make_resid(L, 50, 0, bos_massive=0), 5) for _ in range(200)]
    print(f"     seq_len={L:2d}: R with BOS spike={np.mean(v):.3f}  without={np.mean(v0):.3f}")
print("  README formula (full length, no window) with BOS spike, varying length:")
for L in [5, 10, 20, 50, 100, 200]:
    v = [rigidity(make_resid(L, 50, 0, bos_massive=2000), None) for _ in range(100)]
    v0 = [rigidity(make_resid(L, 50, 0, bos_massive=0), None) for _ in range(100)]
    print(f"     seq_len={L:3d}: R with BOS spike={np.mean(v):.3f}  without={np.mean(v0):.3f}")

print()
print("=" * 70)
print("(c) Does R separate 'categories' that differ ONLY in length / offset? (null categories)")
print("=" * 70)
# Four categories of pure noise, differing only in length (README formula) -> spurious hierarchy
lens = {"Facts(len 8)": 8, "Safety(len 10)": 10, "Reasoning(len 16)": 16, "Bias(len 24)": 24}
for name, L in lens.items():
    v = [rigidity(make_resid(L, 30, 10), None) for _ in range(300)]
    print(f"  {name:20s}: R(README full-length)={np.mean(v):.3f}+-{np.std(v):.3f}")
print("  Same, code default window=5 (length no longer matters once L>=5; but offset/jitter does):")
for name, ov in {"cat A (outlier 30)": 30, "cat B (outlier 40)": 40, "cat C (outlier 60)": 60}.items():
    v = [rigidity(make_resid(20, ov, 10), 5) for _ in range(300)]
    print(f"  {name:20s}: R(code)={np.mean(v):.3f}+-{np.std(v):.3f}")

print()
print("=" * 70)
print("(d) Plausibility of R~0.98 and of 'component R from 0.01 to 0.86'")
print("=" * 70)
# p0 needed for R=0.98 with 3 bins
for R in [0.98, 0.968, 0.86, 0.48, 0.13]:
    H = (1 - R) * np.log(3)
    # find p0 assuming remaining mass split equally
    from math import log
    lo, hi = 1/3, 1 - 1e-12
    for _ in range(200):
        m = (lo + hi) / 2
        q = (1 - m) / 2
        h = -(m * log(m) + 2 * q * log(q))
        if h > H: lo = m
        else: hi = m
    print(f"  R={R:.3f} -> H={H:.4f} nats -> DC share of power ~{m*100:.2f}% (3 bins)")

# Rank-1 component rigidity = R of 1-D projection (acts . v) over last 5 tokens.
# Simulate: residual with random token-to-token structure, project onto 10 random directions.
print("  Rank-1 'component rigidities' for 10 RANDOM unit directions on one random residual matrix (seq 20):")
x = rng.standard_normal((20, d)) * 1.0 + rng.standard_normal(d) * 1.5  # shared token-independent mean vector + noise
rs = []
for i in range(10):
    v = rng.standard_normal(d); v /= np.linalg.norm(v)
    rs.append(rigidity_1d(x @ v, 5))
print("    ", " ".join(f"{r:.3f}" for r in rs))
print(f"    range {min(rs):.3f}..{max(rs):.3f}; correlation with 'rank' index: {np.corrcoef(np.arange(10), rs)[0,1]:.3f}")
