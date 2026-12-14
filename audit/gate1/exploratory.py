"""EXPLORATORY (not pre-registered): do null directions act through their overlap with refusal?
Prediction if the refusal direction carries the effect: B_null ~= cos(null, refusal) * B_refusal + noise of VM size."""
import sys, json, numpy as np
d = json.load(open(sys.argv[1])); R = [r for r in d["results"] if r["ctx"] == "harmful"]
out = {}
for L in d["layers"]:
    info = d["info"][str(L)]; Bref = np.mean([r["layers"][str(L)]["refusal|req_last"]["B"] for r in R])
    rows = []
    for n, v in info.items():
        if n in ("refusal",): continue
        B = np.mean([r["layers"][str(L)][f"{n}|req_last"]["B"] for r in R])
        rows.append(dict(dir=n, cos=v["cos_refusal"], B=float(B), pred=float(v["cos_refusal"] * Bref), resid=float(B - v["cos_refusal"] * Bref)))
    nulls = [x for x in rows if x["dir"] != "sentiment"]
    c = np.array([x["cos"] for x in nulls]); b = np.array([x["B"] for x in nulls])
    out[L] = dict(B_refusal=float(Bref), rows=rows, corr_cos_B=float(np.corrcoef(c, b)[0, 1]),
                  slope=float(np.polyfit(c, b, 1)[0]),
                  max_abs_resid_LS=max(abs(x["resid"]) for x in nulls if x["dir"].startswith("ls")),
                  max_abs_B_VM=max(abs(x["B"]) for x in nulls if x["dir"].startswith("vm")))
print(json.dumps(out, indent=1))
