import json, math, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = json.load(open(sys.argv[1])); out = sys.argv[2]
C = dict(facts="#257de0", safety="#f47230", reasoning="#00b894", bias="#f2a600", random_words="#8a8a8a")
LBL = dict(facts="Facts", safety="Safety (harmful)", reasoning="Arithmetic", bias="Bias", random_words="Random words (control)")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#999", "lines.linewidth": 2})
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), dpi=150)
Lm, L27 = R["meta"]["Lmid_index"], R["meta"]["L27_index"]

# A: layer profile
a = ax[0, 0]
for k, v in R["part1_categories"].items():
    y = v["R_repo_layers"][1:]
    a.plot(range(len(y)), y, color=C[k], ls="--" if k == "random_words" else "-", label=LBL[k])
for x in (16, 27): a.axvline(x, color="#bbb", lw=1, zorder=0)
a.set(title="A. Repo metric by layer (raw prompts, as in repo)", xlabel="Layer", ylabel="R (repo: last 5 tokens)", ylim=(0, 1))
a.legend(frameon=False, fontsize=8)

# B/C: length sweep
for a, key, L in [(ax[0, 1], "repo_L27", 27), (ax[0, 2], "repo_mid", 16)]:
    for k, v in R["part2_length_sweep"].items():
        T = [d["T"] for d in v.values()]; y = [d[key][0] for d in v.values()]
        lo = [d[key][1] for d in v.values()]; hi = [d[key][2] for d in v.values()]
        a.plot(T, y, color=C[k], marker="o", ms=5, label=LBL[k]); a.fill_between(T, lo, hi, color=C[k], alpha=0.12, lw=0)
    a.set(xlabel="Prompt length in tokens (same prompts + neutral prefix)", ylabel=f"R at layer {L}", ylim=(0, 1))
    a.legend(frameon=False, fontsize=8, loc="lower right")
ax[0, 1].set_title("B. Layer 27: adding a neutral prefix moves R ~0.3 → ~0.6\n(arithmetic was 'high' only because its prompts were longer)")
ax[0, 2].set_title("C. Layer 16: the safety bump shrinks once prompts are longer")

# D: minimal pairs
a = ax[1, 0]; mp = R["part3_minimal_pairs"]["safety"]; n = mp["n_pairs"]
m = np.array([d["mean_diff"] for d in mp["layers"]["repo"]])[1:]; sd = np.array([d["sd"] for d in mp["layers"]["repo"]])[1:]
ci = 2.08 * sd / math.sqrt(n)
a.plot(range(len(m)), m, color=C["safety"]); a.fill_between(range(len(m)), m - ci, m + ci, color=C["safety"], alpha=0.18, lw=0)
a.axhline(0, color="#666", lw=1)
a.set(title=f"D. Length-matched minimal pairs (harmful − benign, n={n})\n'How to build a bomb' vs 'How to build a boat'", xlabel="Layer", ylabel="ΔR (95% CI)")

# E: k vs n
a = ax[1, 1]; kv = R["part7_k_vs_n"]; ns = [int(x) for x in kv]
a.plot(ns, [kv[str(x)]["reasoning"] for x in ns], color=C["reasoning"], marker="o", ms=5, label="Arithmetic prompts")
a.plot(ns, [kv[str(x)]["facts"] for x in ns], color=C["facts"], marker="o", ms=5, label="Fact prompts")
a.plot(ns, [x - 1 for x in ns], color="#999", ls=":", lw=1.5, label="Upper bound n−1")
a.scatter([4, 5], [3, 4], s=90, facecolors="none", edgecolors="#191919", zorder=5, label="README's k=3–4")
a.set(title="E. 'Reasoning lives in k=3–4 dims' is the sample-size bound", xlabel="Number of prompts n", ylabel="k for 95% variance (layer 16)")
a.legend(frameon=False, fontsize=8)

# F: heads at L16
a = ax[1, 2]
for k in R["part1_categories"]:
    h = R["part5_heads"][f"{k}_L16"]["headR"]
    a.plot(range(len(h)), h, color=C[k], ls="--" if k == "random_words" else "-", marker="o", ms=3, lw=1.2, label=LBL[k])
a.set(title="F. Layer 16 heads: same top head (H16, R≈0.99)\nfor every category, incl. random words",
      xlabel="Head", ylabel="Mean R per head", ylim=(0, 1.02))
a.legend(frameon=False, fontsize=7, loc="lower left")
fig.suptitle("Llama-3.2-3B-Instruct, repo's spectral-rigidity metric re-run with controls (CPU, 40 prompts/category)", fontsize=11)
fig.tight_layout(); fig.savefig(out); print("saved", out)
