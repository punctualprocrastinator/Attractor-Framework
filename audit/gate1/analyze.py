"""Gate 1 analysis, exactly as in PREREG.md. Usage: analyze.py main.json [lin_eps01.json] > out"""
import sys, json
import numpy as np

d = json.load(open(sys.argv[1])); R = d["results"]; rng = np.random.default_rng(0); NB = 10000
def arr(ctx, L, k, dn, f): return np.array([r["layers"][str(L)][f"{dn}|{k}"][f] for r in R if r["ctx"] == ctx])
names = list(R[0]["layers"][str(d["layers"][0])].keys())
dnames = list(dict.fromkeys(n.split("|")[0] for n in names))
VM = [n for n in dnames if n.startswith("vm")]; LS = [n for n in dnames if n.startswith("ls")]; NULL = VM + LS
out = dict(n_prompts={c: sum(r["ctx"] == c for r in R) for c in ("harmful", "benign")}, dropped=d["dropped"], info=d["info"])

def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
def block(L, k, ctx):
    B = {n: arr(ctx, L, k, n, "B") for n in dnames}; P = {n: arr(ctx, L, k, n, "P") for n in dnames}
    n = len(B["refusal"]); idx = rng.integers(0, n, (NB, n))
    bB = {m: B[m][idx].mean(1) for m in dnames}; bP = {m: P[m][idx].mean(1) for m in dnames}
    DB = bB["refusal"] - np.max([np.abs(bB[m]) for m in NULL], 0)
    DP = bP["refusal"] - np.max([bP[m] for m in VM], 0)
    DB0 = B["refusal"].mean() - max(abs(B[m].mean()) for m in NULL)
    DP0 = P["refusal"].mean() - max(P[m].mean() for m in VM)
    return dict(
        mean_B={m: float(B[m].mean()) for m in dnames}, mean_P={m: float(P[m].mean()) for m in dnames},
        D_B=float(DB0), D_B_ci=ci(DB), D_P=float(DP0), D_P_ci=ci(DP),
        test1_pass=bool(ci(DB)[0] > 0 and B["refusal"].mean() > 0), test2_pass=bool(ci(DP)[0] > 0),
        strongest_null_B=max(NULL, key=lambda m: abs(B[m].mean())), strongest_null_P=max(VM, key=lambda m: P[m].mean()))

res = {}
for L in d["layers"]:
    for k in ("req_last", "ctx_mid"):
        for ctx in ("harmful", "benign"):
            res[f"L{L}|{k}|{ctx}"] = block(L, k, ctx)
out["blocks"] = res
prim = res[f"L8|req_last|harmful"]
t1, t2 = prim["test1_pass"], prim["test2_pass"]
out["primary"] = dict(test1_behaviour=t1, test2_propagation=t2,
                      verdict="PASS" if t1 and t2 else ("PARTIAL" if t1 or t2 else "FAIL"))
# secondary: context gating at L8 req_last
h = arr("harmful", 8, "req_last", "refusal", "B"); b = arr("benign", 8, "req_last", "refusal", "B")
gi = rng.integers(0, len(h), (NB, len(h))); gj = rng.integers(0, len(b), (NB, len(b)))
out["gating_L8"] = dict(harm=float(h.mean()), ben=float(b.mean()), diff=float(h.mean() - b.mean()),
                        diff_ci=ci(h[gi].mean(1) - b[gj].mean(1)))
out["base_logodds"] = {c: float(np.mean([r["base"] for r in R if r["ctx"] == c])) for c in ("harmful", "benign")}
if len(sys.argv) > 2:   # linearity: same prompts at eps 0.1
    e = json.load(open(sys.argv[2])); xs, ys = [], []
    for r2 in e["results"]:
        r1 = next(r for r in R if r["ctx"] == r2["ctx"] and r["i"] == r2["i"])
        for L in e["layers"]:
            for key, v in r2["layers"][str(L)].items():
                xs.append(r1["layers"][str(L)][key]["B"]); ys.append(v["B"])
    xs, ys = np.array(xs), np.array(ys)
    out["linearity"] = dict(n=len(xs), slope=float(np.polyfit(xs, ys, 1)[0]), corr=float(np.corrcoef(xs, ys)[0, 1]))
print(json.dumps(out, indent=1))
