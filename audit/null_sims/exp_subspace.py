"""Subspace / dimensionality null models for the attractor_analysis.py & spectral_mi_reasoning.py pipelines."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rigidity import rigidity_1d

rng = np.random.default_rng(1)
d = 3072

print("=" * 70)
print("0. Null distribution of R (code, window=5) for pure white noise")
print("=" * 70)
v = np.array([rigidity_1d(rng.standard_normal(5), 5) for _ in range(20000)])
print(f"  mean={v.mean():.3f} sd={v.std():.3f} q05={np.quantile(v,.05):.3f} q50={np.quantile(v,.5):.3f} q95={np.quantile(v,.95):.3f}")
print(f"  P(R<0.02)={np.mean(v<0.02):.3f}  P(R>0.48)={np.mean(v>0.48):.3f}  P(R>0.86)={np.mean(v>0.86):.3f}")
mx = np.array([max(rigidity_1d(rng.standard_normal(5), 5) for _ in range(24)) for _ in range(2000)])
print(f"  max over 24 'heads' of pure-noise R: mean={mx.mean():.3f}, q05={np.quantile(mx,.05):.3f}  (scan_layer_heads argmax selection bias)")

print()
print("=" * 70)
print("1. k chosen by variance threshold is bounded by n_samples (rank bound)")
print("=" * 70)
def k_reasoning(X, thr=0.95):  # spectral_mi_reasoning.py:83-94
    Xc = X - X.mean(0)
    S = np.linalg.svd(Xc, compute_uv=False)
    var = S**2 / (S**2).sum(); cum = np.cumsum(var)
    k = int((cum < thr).sum()) + 1
    k = min(k, len(S))
    return k, cum[k-1]

def k_attractor(X, W=None, thr=0.99, max_rank=50):  # attractor_analysis.py:131-146 (no centering)
    Xt = X if W is None else X @ W.T
    S = np.linalg.svd(Xt, compute_uv=False)
    cum = np.cumsum(S**2) / (S**2).sum()
    k = min(int(np.searchsorted(cum, thr)) + 1, max_rank)
    return k, cum[k-1]

for n in [3, 4, 5, 6, 8, 20, 60, 130]:
    X = rng.standard_normal((n, d)) + 3 * rng.standard_normal(d)  # isotropic random 'activations' with common mean
    k1, c1 = k_reasoning(X)
    k2, c2 = k_attractor(X)
    k3, c3 = k_attractor(X, max_rank=10**6)
    print(f"  n={n:4d} random isotropic vectors: reasoning-k={k1:3d} ({c1*100:.1f}%)  "
          f"attractor-k={k2:3d} ({c2*100:.1f}%)  attractor-k(no max_rank cap)={k3:4d}")
print("  Note: find_reasoning_enforcer_heads ships exactly 4 prompts per domain -> centered rank <= 3.")

print()
print("=" * 70)
print("2. 'Effective rank ~120' of a single head's OV matrix is ~ its maximal rank d_head=128")
print("=" * 70)
def eff_rank_threshold(S, thr=0.99):  # spectral_projection_ext.py:363-365 (uses sum of S, not S^2)
    c = np.cumsum(S) / S.sum(); return int(np.searchsorted(c, thr)) + 1
for trial in range(3):
    WV = rng.standard_normal((128, d)) / np.sqrt(d)
    WO = rng.standard_normal((d, 128)) / np.sqrt(128)
    S = np.linalg.svd(WO @ WV, compute_uv=False)
    S = S[:200]
    print(f"  random head OV: nonzero SVs={np.sum(S>1e-6*S[0])}, eff_rank_threshold(0.99)={eff_rank_threshold(S)}, "
          f"ratio-method={(S.sum()**2/(S**2).sum()):.1f}")
# anisotropic head (decaying spectrum) for comparison
WV = (rng.standard_normal((128, d)) / np.sqrt(d)) * np.linspace(2, .2, 128)[:, None]
WO = rng.standard_normal((d, 128)) / np.sqrt(128)
S = np.linalg.svd(WO @ WV, compute_uv=False)[:200]
print(f"  anisotropic head (SV decay 10x): eff_rank_threshold(0.99)={eff_rank_threshold(S)}")

print()
print("=" * 70)
print("3. Principal angles / projection overlap between RANDOM subspaces in R^3072")
print("=" * 70)
def angles(B1, B2):  # attractor_analysis.py:558-562
    S = np.linalg.svd(B1.T @ B2, compute_uv=False)
    return np.degrees(np.arccos(np.clip(S, -1, 1)))
def overlap(B1, B2):  # attractor_analysis.py:553
    P1 = B1 @ B1.T; P2 = B2 @ B2.T
    return np.linalg.norm(P1 @ P2) / np.linalg.norm(P1)
def orth(k, D=d):
    q, _ = np.linalg.qr(rng.standard_normal((D, k))); return q
for k in [1, 2, 3, 5, 10, 20, 50]:
    a_min, a_max, ov = [], [], []
    for _ in range(30):
        B1, B2 = orth(k), orth(k)
        a = angles(B1, B2); a_min.append(a.min()); a_max.append(a.max()); ov.append(overlap(B1, B2))
    print(f"  k={k:3d}: min angle={np.mean(a_min):5.1f} deg, max angle={np.mean(a_max):5.1f} deg, overlap={np.mean(ov)*100:5.2f}%")
print("  README: 'principal angles 87.6-89.6 deg, overlap 2.5%' for Violence vs Drugs.")

print()
print("  Pipeline-faithful null: extract_attractor_subspace for two DIFFERENT heads on the SAME random inputs.")
print("  Subspace lies in range(W_O_head) (128-d per head); different heads' output ranges are near-orthogonal by construction.")
n = 8
X = rng.standard_normal((n, d)) + 2 * rng.standard_normal(d)
heads = []
for h in range(2):
    WV = rng.standard_normal((128, d)) / np.sqrt(d)
    WO = rng.standard_normal((d, 128)) / np.sqrt(128)
    W = WO @ WV
    Xt = X @ W.T
    _, S, Vh = np.linalg.svd(Xt, full_matrices=False)
    cum = np.cumsum(S**2) / (S**2).sum()
    k = min(int(np.searchsorted(cum, 0.99)) + 1, 50)
    heads.append(Vh[:k].T)
a = angles(heads[0], heads[1])
print(f"  same inputs (n={n}), two random heads: k={heads[0].shape[1]},{heads[1].shape[1]}; angles {a.min():.1f}-{a.max():.1f} deg; overlap {overlap(*heads)*100:.2f}%")

print()
print("=" * 70)
print("4. Stacking per-head outputs from different heads/layers into one PCA (create_killer_visualization.py)")
print("=" * 70)
# Three 'categories' = identical random process, but each read through a different random 128-d head readout.
src = rng.standard_normal((24, d))
groups = []
for g in range(3):
    W = rng.standard_normal((128, d)) / np.sqrt(d)
    b = rng.standard_normal(128) * 0.5   # per-head bias/sink offset
    groups.append(src[g*8:(g+1)*8] @ W.T + b)
allg = np.vstack(groups); allg = allg - allg.mean(0)
U, S, Vt = np.linalg.svd(allg, full_matrices=False)
coords = allg @ Vt[:3].T
cents = [coords[i*8:(i+1)*8].mean(0) for i in range(3)]
within = np.mean([np.linalg.norm(coords[i*8:(i+1)*8] - cents[i], axis=1).mean() for i in range(3)])
between = np.mean([np.linalg.norm(cents[i]-cents[j]) for i in range(3) for j in range(i+1, 3)])
print(f"  pure-noise inputs, 3 random heads: PC var explained={S[:3]**2/(S**2).sum()}")
print(f"  mean within-cluster radius={within:.2f}, mean centroid separation={between:.2f}  -> 'geometric independence' from coordinate mismatch alone")
