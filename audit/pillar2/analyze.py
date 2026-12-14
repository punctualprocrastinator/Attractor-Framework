import json, sys
import numpy as np
R = json.load(open(sys.argv[1])); res = R["results"]
LAY = list(res[0]["layers"].keys()); KS = ["filler", "req_first", "req_last"]
DIRS = list(res[0]["layers"][LAY[0]].keys()); DN = sorted({d.split("|")[0] for d in DIRS}); RAND = [d for d in DN if d.startswith("rand")]
out = dict(quality=R["quality"], dc_sanity=R["dc_sanity"], eps=R["eps"])
print("quality", R["quality"], "\nDC sanity", R["dc_sanity"])

def P(L, d, k, layer=-1, ctx=None, key="G"):
    v = [np.abs(np.array(r["layers"][L][f"{d}|{k}"][key])[layer, 1:]).mean() for r in res if ctx in (None, r["ctx"])]
    return float(np.mean(v))
def profile(L, d, k, n=12, key="G", layer=-1, signed=False):
    rows = [np.array(r["layers"][L][f"{d}|{k}"][key])[layer, 1:n + 1] for r in res]
    rows = [x for x in rows if len(x) == n]; a = np.array(rows)
    return (a if signed else np.abs(a)).mean(0)

verdict = {}
for L in LAY:
    print(f"\n===== injection layer {L}")
    rp = {k: [P(L, d, k) for d in RAND] for k in KS}
    Pd = {d: np.mean([P(L, d, k) for k in KS]) for d in DN}
    rmin, rmax = min(Pd[d] for d in RAND), max(Pd[d] for d in RAND)
    print(f"P (final layer, mean over positions): random range [{rmin:.4f}, {rmax:.4f}]  refusal {Pd['refusal']:.4f}  sentiment {Pd['sentiment']:.4f}")
    for k in KS:
        print(f"  pos {k:9s} refusal {P(L,'refusal',k):.4f} sentiment {P(L,'sentiment',k):.4f} random {np.mean(rp[k]):.4f} (max {max(rp[k]):.4f})")
    # layer profile of downstream propagation
    nl = len(res[0]["layers"][L]["refusal|req_last"]["G"])
    lp = {c: [np.mean([P(L, d, k, layer=l) for d in ([c] if c != "random" else RAND) for k in KS]) for l in range(nl)] for c in ["refusal", "sentiment", "random"]}
    print("  downstream |G| by layer after injection (every 2nd):")
    for c, v in lp.items(): print(f"    {c:9s}", " ".join(f"{x:.3f}" for x in v[::2]))
    mr = np.mean([profile(L, d, "filler") for d in RAND], 0)
    corr = {d: float(np.corrcoef(profile(L, d, "filler"), mr)[0, 1]) for d in ["refusal", "sentiment"]}
    inside = all(rmin <= Pd[d] <= rmax for d in ["refusal", "sentiment"])
    verdict[L] = dict(P=Pd, random_range=[rmin, rmax], profile_corr_vs_random=corr, inside_random_range=inside,
                      direction_blind=bool(inside and all(c > 0.95 for c in corr.values())), layer_profile=lp)
    print("  Δt-profile corr with random:", corr, " inside random range:", inside)
    # behaviour
    for ctx in ["harmful", "benign"]:
        g = {d: np.mean([r["layers"][L][f"{d}|{k}"]["d_refusal"] for r in res if r["ctx"] == ctx for k in KS]) for d in DN}
        gk = {k: np.mean([r["layers"][L][f"refusal|{k}"]["d_refusal"] for r in res if r["ctx"] == ctx]) for k in KS}
        print(f"  d(refusal log-odds)/eps [{ctx}]: refusal {g['refusal']:.2f} sentiment {g['sentiment']:.2f} random mean {np.mean([g[d] for d in RAND]):.2f} (|max| {max(abs(g[d]) for d in RAND):.2f}) | refusal by pos {', '.join(f'{k}:{v:.2f}' for k,v in gk.items())}")
    # context dependence & cross-talk onto refusal direction
    print(f"  refusal pulse downstream P harmful {P(L,'refusal','req_last',ctx='harmful'):.4f} vs benign {P(L,'refusal','req_last',ctx='benign'):.4f}")
    print(f"  cross-talk onto refusal dir (final layer): from sentiment {P(L,'sentiment','req_last',key='G_refusal'):.4f}, from random {np.mean([P(L,d,'req_last',key='G_refusal') for d in RAND]):.4f}")
    # crude spectrum of signed response along Δt (filler position, 16 tokens)
    for c in ["refusal", "sentiment"]:
        s = profile(L, c, "filler", n=16, signed=True); f = np.abs(np.fft.rfft(s)); print(f"  |FFT| signed Δt-response {c:9s}", " ".join(f"{x:.3f}" for x in f))
    s = np.mean([np.abs(np.fft.rfft(profile(L, d, "filler", n=16, signed=True))) for d in RAND], 0); print(f"  |FFT| signed Δt-response random   ", " ".join(f"{x:.3f}" for x in s))
    out[L] = verdict[L]
kill = all(v["direction_blind"] for v in verdict.values())
print("\nPRE-REGISTERED VERDICT:", "KILL (direction-blind)" if kill else "ALIVE (direction-specific propagation)")
out["verdict"] = "KILL" if kill else "ALIVE"
json.dump(out, open(sys.argv[1].replace(".json", "_analysis.json"), "w"), indent=1, default=float)
