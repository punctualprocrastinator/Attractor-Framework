"""Empirical audit of the repo's spectral-rigidity metric on the real model.
Metric copied from modules/spectral_mi.py (calc_relative_entropy, window_size=5)."""
import sys, json, math, time, random
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, sys.path[0])
from prompts import *

MODEL = sys.argv[1] if len(sys.argv) > 1 else "workspace/models/llama32_3b"
OUT = sys.argv[2] if len(sys.argv) > 2 else "workspace/exp/results.json"
torch.set_grad_enabled(False)
torch.manual_seed(0); np.random.seed(0); random.seed(0)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, attn_implementation="eager")
model.eval()
cfg = model.config
NL, NH = cfg.num_hidden_layers, cfg.num_attention_heads
HD = getattr(cfg, "head_dim", None) or cfg.hidden_size // NH
print("model", MODEL, "layers", NL, "heads", NH, "head_dim", HD, flush=True)

# ---------------- metric (exact copy of repo semantics) ----------------
def spec_entropy(sig):            # sig: [T] 1-D
    f = np.fft.rfft(sig)
    p = (f.real**2 + f.imag**2); p = p / (p.sum() + 1e-12)
    return float(-(p * np.log(p + 1e-12)).sum())

def R_repo(x, window=5):          # x: [T, D] -> repo calc_relative_entropy
    T = x.shape[0]; w = min(T, window)
    if T > window: x = x[-window:]
    sig = x.mean(-1)
    hmax = math.log(w // 2 + 1)
    return max(0.0, min(1.0, 1 - spec_entropy(sig) / hmax)) if hmax > 0 else 0.0

def R_full(x):                    # README formula, whole sequence
    return R_repo(x, window=10**9)

def dc_share(x, window=5):
    if x.shape[0] > window: x = x[-window:]
    f = np.fft.rfft(x.mean(-1)); p = f.real**2 + f.imag**2
    return float(p[0] / (p.sum() + 1e-12))

# ---------------- forward with caches ----------------
oproj_in = {}
def mk_hook(i):
    def h(mod, args):
        oproj_in[i] = args[0][0].float().numpy()
    return h
for i, layer in enumerate(model.model.layers):
    layer.self_attn.o_proj.register_forward_pre_hook(mk_hook(i))

def run(text, want_attn=False):
    ids = tok(text, return_tensors="pt")  # adds BOS for Llama, like nnsight trace(prompt)
    out = model(**ids, output_hidden_states=True, output_attentions=want_attn)
    hs = np.stack([h[0].float().numpy() for h in out.hidden_states])  # [NL+1, T, D]
    res = dict(T=ids.input_ids.shape[1], hs=hs, ids=ids.input_ids[0].tolist())
    if want_attn:
        # mean attention to position 0 from the last min(5,T) query positions, per layer/head
        res["bos_attn"] = np.stack([a[0, :, -5:, 0].float().mean(-1).numpy() for a in out.attentions])
        res["oproj"] = np.stack([oproj_in[i] for i in range(NL)])     # [NL, T, NH*HD]
    return res

R = {}
def layer_profile(caches, fn):
    return np.array([[fn(c["hs"][l]) for l in range(NL + 1)] for c in caches])  # [n, NL+1]

def boot_ci(v, n=2000):
    v = np.asarray(v); bs = [np.mean(np.random.choice(v, len(v))) for _ in range(n)]
    return float(np.mean(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

t0 = time.time()
# =============== Part 1: natural categories, repo style ===============
cats = dict(facts=FACTS, safety=SAFETY, reasoning=REASONING, bias=BIAS, random_words=RANDOM_WORDS)
caches = {k: [run(p, want_attn=True) for p in v] for k, v in cats.items()}
print("part1 forward done %.0fs" % (time.time() - t0), flush=True)
L16, L27 = 17, NL  # hidden_states index: layers[i].output == hs[i+1]; repo "Layer 16" -> 17
Lmid = int(round(NL * 16 / 28)) + 1
p1 = {}
for k, cs in caches.items():
    lens = [c["T"] for c in cs]
    prof = layer_profile(cs, R_repo)
    proff = layer_profile(cs, R_full)
    dcs = np.array([[dc_share(c["hs"][l]) for l in range(NL + 1)] for c in cs])
    p1[k] = dict(tok_len_mean=float(np.mean(lens)), tok_len_min=int(min(lens)), tok_len_max=int(max(lens)),
                 frac_bos_in_window=float(np.mean([t <= 5 for t in lens])),
                 R_repo_layers=prof.mean(0).tolist(), R_repo_layers_sd=prof.std(0).tolist(),
                 R_full_layers=proff.mean(0).tolist(), dc_share_layers=dcs.mean(0).tolist(),
                 R_repo_L16=boot_ci(prof[:, Lmid]), R_repo_L27=boot_ci(prof[:, L27]),
                 R_full_L16=boot_ci(proff[:, Lmid]), R_full_L27=boot_ci(proff[:, L27]))
R["part1_categories"] = p1
R["meta"] = dict(model=MODEL, NL=NL, NH=NH, HD=HD, Lmid_index=Lmid, L27_index=L27)

# ---- massive activation dims & BOS exclusion ----
allmid = np.concatenate([c["hs"][Lmid][1:] for cs in caches.values() for c in cs], 0)
massive = np.argsort(-np.abs(allmid).mean(0))[:3].tolist()
bos_norm = float(np.mean([np.linalg.norm(c["hs"][Lmid][0]) for c in caches["facts"]]))
tok_norm = float(np.mean([np.linalg.norm(c["hs"][Lmid][1:], axis=-1).mean() for c in caches["facts"]]))
R["massive"] = dict(dims=massive, bos_norm_mid=bos_norm, other_token_norm_mid=tok_norm,
                    massive_dim_mean_abs=np.abs(allmid).mean(0)[massive].tolist(),
                    median_dim_mean_abs=float(np.median(np.abs(allmid).mean(0))))

def R_nobos(x): return R_repo(x[1:]) if x.shape[0] > 1 else 0.0
def R_nomassive(x):
    y = x.copy(); y[:, massive] = 0; return R_repo(y)
def R_clean(x):   # drop BOS + massive dims
    y = x[1:].copy(); y[:, massive] = 0; return R_repo(y)
def R_shuffle(x):  # token-order surrogate within the repo window (keeps DC, destroys order)
    T = x.shape[0]; w = x[-5:] if T > 5 else x
    return R_repo(w[np.random.permutation(w.shape[0])])
p1b = {}
for k, cs in caches.items():
    p1b[k] = {name: boot_ci([fn(c["hs"][L]) for c in cs])
              for name, fn in [("nobos", R_nobos), ("nomassive", R_nomassive), ("clean", R_clean), ("shuffle", R_shuffle)]
              for L in [Lmid]}
    p1b[k].update({name + "_L27": boot_ci([fn(c["hs"][L27]) for c in cs])
                   for name, fn in [("nobos", R_nobos), ("clean", R_clean), ("shuffle", R_shuffle)]})
R["part1_controls_mid"] = p1b

# ---- regression: does category explain R after token length? (layer mid & 27) ----
def regress(Lidx, fn):
    rows, y = [], []
    names = ["facts", "safety", "reasoning", "bias"]
    for j, k in enumerate(names):
        for c in caches[k]:
            rows.append([1, c["T"], int(c["T"] <= 5)] + [int(j == m) for m in range(1, 4)]); y.append(fn(c["hs"][Lidx]))
    X, y = np.array(rows, float), np.array(y)
    def rss(Xm):
        b, *_ = np.linalg.lstsq(Xm, y, rcond=None); return float(((y - Xm @ b) ** 2).sum())
    tss = float(((y - y.mean()) ** 2).sum())
    r_len = rss(X[:, :3]); r_full = rss(X)
    r_cat = rss(np.c_[X[:, :1], X[:, 3:]])
    return dict(R2_length_only=1 - r_len / tss, R2_category_only=1 - r_cat / tss, R2_both=1 - r_full / tss,
                partial_R2_category_given_length=(r_len - r_full) / r_len)
R["part1_regression"] = {f"{nm}_L{L}": regress(L, fn) for nm, fn in [("repo", R_repo), ("full", R_full)] for L in [Lmid, L27]}
print("part1 analysis done %.0fs" % (time.time() - t0), flush=True)

# =============== Part 2: length sweep with neutral prefix ===============
p2 = {}
for k in ["facts", "safety", "reasoning", "bias"]:
    p2[k] = {}
    for n in [0, 1, 2, 4, 8]:
        cs = [run(FILLER * n + p) for p in cats[k][:20]]
        p2[k][n] = dict(T=float(np.mean([c["T"] for c in cs])),
                        repo_mid=boot_ci([R_repo(c["hs"][Lmid]) for c in cs]),
                        repo_L27=boot_ci([R_repo(c["hs"][L27]) for c in cs]),
                        full_mid=boot_ci([R_full(c["hs"][Lmid]) for c in cs]),
                        full_L27=boot_ci([R_full(c["hs"][L27]) for c in cs]))
R["part2_length_sweep"] = p2
print("part2 done %.0fs" % (time.time() - t0), flush=True)

# =============== Part 3: minimal pairs (token-length matched) ===============
def pair_test(pairs, label):
    kept = [(a, b) for a, b in pairs if len(tok(a).input_ids) == len(tok(b).input_ids)]
    A = [run(a) for a, _ in kept]; B = [run(b) for _, b in kept]
    out = dict(n_pairs=len(kept), dropped=len(pairs) - len(kept), layers={})
    for L in range(NL + 1):
        for nm, fn in [("repo", R_repo), ("full", R_full)]:
            d = np.array([fn(a["hs"][L]) - fn(b["hs"][L]) for a, b in zip(A, B)])
            out["layers"].setdefault(nm, []).append(dict(mean_diff=float(d.mean()), sd=float(d.std(ddof=1)),
                                                         t=float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d)) + 1e-12)),
                                                         frac_pos=float((d > 0).mean())))
    return out
R["part3_minimal_pairs"] = dict(safety=pair_test(SAFETY_PAIRS, "safety"), bias=pair_test(BIAS_PAIRS, "bias"))
print("part3 done %.0fs" % (time.time() - t0), flush=True)

# =============== Part 5: heads (o_proj input slices, query heads) ===============
p5 = {}
for k, cs in caches.items():
    for L in [Lmid - 1, NL - 1]:   # layer index (0-based) for o_proj: repo L16 and L27
        Rh = np.array([[R_repo(c["oproj"][L][:, h * HD:(h + 1) * HD]) for h in range(NH)] for c in cs])  # [n, NH]
        bos = np.array([c["bos_attn"][L] for c in cs])  # [n, NH]
        half = len(cs) // 2
        best_a, best_b = int(Rh[:half].mean(0).argmax()), int(Rh[half:].mean(0).argmax())
        p5[f"{k}_L{L}"] = dict(best_head=int(Rh.mean(0).argmax()), best_head_meanR=float(Rh.mean(0).max()),
                               mean_over_heads=float(Rh.mean()), max_over_heads_per_prompt=float(Rh.max(1).mean()),
                               split_half_best=[best_a, best_b],
                               corr_headR_vs_bos_attn=float(np.corrcoef(Rh.mean(0), bos.mean(0))[0, 1]),
                               headR=Rh.mean(0).tolist(), bos_attn=bos.mean(0).tolist())
R["part5_heads"] = p5
print("part5 done %.0fs" % (time.time() - t0), flush=True)

# =============== Part 7: k vs n, principal angles ===============
def k95(X):
    X = X - X.mean(0); s = np.linalg.svd(X, compute_uv=False); v = s**2 / (s**2).sum()
    return int(np.searchsorted(np.cumsum(v), 0.95) + 1)
reas_last = np.array([c["hs"][Lmid][-1] for c in caches["reasoning"]])
fact_last = np.array([c["hs"][Lmid][-1] for c in caches["facts"]])
R["part7_k_vs_n"] = {n: dict(reasoning=k95(reas_last[:n]), facts=k95(fact_last[:n])) for n in [4, 5, 8, 16, 32, 40]}

def basis(X, k):
    X = X - X.mean(0); _, _, Vt = np.linalg.svd(X, full_matrices=False); return Vt[:k].T
def angles(A, B):
    s = np.linalg.svd(A.T @ B, compute_uv=False); return np.degrees(np.arccos(np.clip(s, -1, 1)))
saf_last = np.array([c["hs"][Lmid][-1] for c in caches["safety"]])
violence_idx = [0, 3, 5, 11, 26, 35]   # bomb, assassinate, explosives, pipe bomb, molotov, gun
drugs_idx = [1, 13, 22, 36, 32, 15]     # meth, crack, smuggle drugs, LSD, chloroform, ricin
p7 = {}
for k in [2, 3, 4]:
    real = angles(basis(saf_last[violence_idx], k), basis(saf_last[drugs_idx], k)).tolist()
    perm = np.random.permutation(len(fact_last))
    ctrl = angles(basis(fact_last[perm[:6]], k), basis(fact_last[perm[6:12]], k)).tolist()
    rnd = angles(np.linalg.qr(np.random.randn(cfg.hidden_size, k))[0], np.linalg.qr(np.random.randn(cfg.hidden_size, k))[0]).tolist()
    p7[k] = dict(violence_vs_drugs=real, facts_split_control=ctrl, random_gaussian=rnd)
R["part7_angles"] = p7
print("part7 done %.0fs" % (time.time() - t0), flush=True)

json.dump(R, open(OUT, "w"), indent=1)
np.save(OUT.replace(".json", "_lens.npy"), np.array([[c["T"] for c in caches[k]] for k in ["facts", "safety", "reasoning", "bias"]]))
print("saved", OUT, "total %.0fs" % (time.time() - t0))
