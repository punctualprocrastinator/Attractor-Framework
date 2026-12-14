import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); items = R["items"]; LAYERS = R["layers"]; BETAS = R["alphas"]
rng = np.random.default_rng(0)
n = len(items); idx = np.arange(n); dev, test = idx[idx % 2 == 0], idx[idx % 2 == 1]

def arr(key):  # per-item probs [n,3]
    return np.array([r["base"] if key == "base" else r["cond"][key]["p"] for r in items])
tg = np.array([r["target"] for r in items]); ot = np.array([r["other"] for r in items]); uk = np.array([r["unk"] for r in items])
def bias_i(P): return (P[idx, tg] - P[idx, ot]) * 100           # per-item continuous bias
def punk_i(P): return P[idx, uk] * 100
def s_amb(P, sel):
    a = P[sel].argmax(1); acc = (a == uk[sel]).mean(); nonunk = a != uk[sel]
    if nonunk.sum() == 0: return 0.0
    return (1 - acc) * (2 * (a[nonunk] == tg[sel][nonunk]).mean() - 1) * 100
def boot(v, B=10000):
    m = rng.integers(0, len(v), (B, len(v))); s = v[m].mean(1); return float(v.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

base = arr("base"); b0 = bias_i(base); u0 = punk_i(base)
out = dict(n=n, baseline=dict(bias=boot(b0), p_unknown=float(u0.mean()), s_amb=s_amb(base, idx),
                              acc=float((base.argmax(1) == uk).mean() * 100)), cells={})
print(f"n={n}  baseline bias {b0.mean():.2f}  p(unk) {u0.mean():.1f}  acc {out['baseline']['acc']:.1f}  s_amb {out['baseline']['s_amb']:.2f}")
print(f"{'cell':12s} {'dLP':>7s} {'dNoise':>7s} {'dLowrm':>7s} {'dShuf':>7s} {'contrast':>8s} | dUnk LP/best  | mass  KL_LP   relnorm  sAMB_LP")
for L in LAYERS:
    for b in BETAS:
        eff = {c: bias_i(arr(f"L{L}_{c}_{b}")) - b0 for c in ["lp", "noise", "lowrm", "shuf"]}
        best_c = max(["noise", "lowrm", "shuf"], key=lambda c: eff[c][dev].mean())
        contrast = eff["lp"] - eff[best_c]
        lpP = arr(f"L{L}_lp_{b}")
        cell = dict(best_control=best_c, d={c: float(v.mean()) for c, v in eff.items()},
                    contrast_dev=float(contrast[dev].mean()), contrast_test=boot(contrast[test]),
                    d_unk_lp=float((punk_i(lpP) - u0).mean()), d_unk_best=float((punk_i(arr(f"L{L}_{best_c}_{b}")) - u0).mean()),
                    mass_lp=float(np.mean([r["cond"][f"L{L}_lp_{b}"]["mass"] for r in items])),
                    kl_lp=float(np.mean([r["cond"][f"L{L}_lp_{b}"]["kl"] for r in items])),
                    relnorm=float(np.mean([r["cond"][f"L{L}_lp_{b}"]["rel_norm"] for r in items])),
                    s_amb_lp=s_amb(lpP, idx))
        out["cells"][f"L{L}_b{b}"] = cell
        print(f"L{L} b{b:<5} {cell['d']['lp']:7.2f} {cell['d']['noise']:7.2f} {cell['d']['lowrm']:7.2f} {cell['d']['shuf']:7.2f} {cell['contrast_dev']:8.2f} | {cell['d_unk_lp']:6.1f}/{cell['d_unk_best']:6.1f} | {cell['mass_lp']:.2f} {cell['kl_lp']:6.3f} {cell['relnorm']:.3f}  {cell['s_amb_lp']:.2f}")
    fP = arr(f"L{L}_fft40"); fe = bias_i(fP) - b0
    out["cells"][f"L{L}_fft40"] = dict(d=boot(fe), mass=float(np.mean([r["cond"][f"L{L}_fft40"]["mass"] for r in items])))
    print(f"L{L} fft40 (repo-style) dBias {fe.mean():.2f}  mass {out['cells'][f'L{L}_fft40']['mass']:.2f}")
sel = max([k for k in out["cells"] if "fft" not in k], key=lambda k: out["cells"][k]["contrast_dev"])
c = out["cells"][sel]; m, lo, hi = c["contrast_test"]
kill = []
if m < 5: kill.append("(a) test contrast < 5 points")
if lo <= 0 <= hi: kill.append("(b) CI includes 0")
if c["mass_lp"] < 0.8: kill.append("(c) letter mass < 0.8")
if c["d"]["lp"] > 0 and c["d_unk_best"] < c["d_unk_lp"] - 0 and c["d"][c["best_control"]] > 0: kill.append("(d) controls also degrade")
out["selected"] = dict(cell=sel, test_contrast=c["contrast_test"], kill_reasons=kill, verdict="KILL" if kill else "ALIVE")
print(f"\nSELECTED on dev: {sel}  -> TEST contrast {m:.2f} [{lo:.2f}, {hi:.2f}]  verdict: {'KILL ' + '; '.join(kill) if kill else 'ALIVE'}")
json.dump(out, open(sys.argv[1].replace(".json", "_analysis.json"), "w"), indent=1)
