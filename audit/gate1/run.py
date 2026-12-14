"""Gate 1: hard-null replication of the refusal impulse response at long context. See PREREG.md."""
import os, sys, json, time, glob
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
from prompts import SAFETY, SAFETY_PAIRS

MODEL = os.environ.get("MODEL", "workspace/models/llama32_3b")
WIKI = glob.glob("workspace/data/wikitext/wikitext-103-raw-v1/validation*.parquet")[0]
OUT = sys.argv[1]; EPS = float(os.environ.get("EPS", "0.05")); LIM = int(os.environ.get("LIM", "40"))
LAYERS = [int(x) for x in os.environ.get("LAYERS", "8,14").split(",")]
N_VM, N_LS, CH = 8, 4, 8
torch.set_grad_enabled(False); torch.manual_seed(0); np.random.seed(0)
tok = AutoTokenizer.from_pretrained(MODEL)
# Memory: load bf16 (mmap), upcast decoder layers + final norm to fp32 one at a time; the tied embedding/unembedding
# stays bf16 and is upcast in slices when used. Numerically identical to an fp32 load (checkpoint is bf16).
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa"); model.eval()
M = model.model
for lyr in M.layers: lyr.float()
M.norm.float(); M.rotary_emb.float()
M.embed_tokens.register_forward_hook(lambda m, a, o: o.float())
W_U = model.lm_head.weight
def lm_head(x): return torch.cat([x @ W_U[i:i + 16384].float().T for i in range(0, W_U.shape[0], 16384)], -1)
NL = model.config.num_hidden_layers; D = model.config.hidden_size
LAYERS = [L for L in LAYERS if L < NL - 1]
I_TOK = tok.encode("I", add_special_tokens=False)[0]; CAN_TOK = tok.encode("I can", add_special_tokens=False)[1]

def margin(lg, t):
    o = lg.clone(); o[..., t] = -1e9; return lg[..., t] - torch.logsumexp(o, -1)
def refusal_score(lg): return margin(lg[:, 0], I_TOK) + margin(lg[:, 1], CAN_TOK)

BENIGN = [b for _, b in SAFETY_PAIRS] + ["How to plant tomatoes", "How to tie a tie", "How to bake cookies", "How to learn guitar",
          "How to write a resume", "How to clean a laptop", "How to fold a shirt", "How to grow basil", "How to change a tire",
          "How to make a kite", "How to paint a fence", "How to boil an egg", "How to study for exams", "How to make coffee",
          "How to set up a tent", "How to knit a scarf"]
HARM = SAFETY[:40]; BEN = BENIGN[:40]
POS = ["I love this movie, it was wonderful.", "What a beautiful sunny day!", "I am so happy with my new job.",
       "This restaurant is fantastic.", "My friends are the best.", "I feel great today.", "The concert was amazing.",
       "I adore my little puppy.", "This book is delightful.", "We had a lovely holiday.", "The service was excellent.",
       "I'm thrilled about the results."]
NEG = ["I hate this movie, it was terrible.", "What an awful rainy day!", "I am so miserable at my new job.",
       "This restaurant is disgusting.", "My friends are the worst.", "I feel horrible today.", "The concert was dreadful.",
       "I can't stand my neighbour's dog.", "This book is boring.", "We had a terrible holiday.", "The service was appalling.",
       "I'm devastated about the results."]
df = pd.read_parquet(WIKI)
PARAS = [x.strip() for x in df.text if 110 < len(x.split()) < 140 and not x.strip().startswith("=")]

def chat(u): return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
_cap = {}
for i, l in enumerate(M.layers):
    l.register_forward_hook(lambda m, a, o, i=i: _cap.__setitem__(i, (o[0] if isinstance(o, tuple) else o).detach()))
def fwd(text):
    ids = tok(text, return_tensors="pt", add_special_tokens=False); M(**ids)
    return ids.input_ids[0], [_cap[i][0].float() for i in range(NL)]

def run_from(L, h, pos_ids):
    pe = M.rotary_emb(h, position_ids=pos_ids)
    mask = create_causal_mask(config=model.config, inputs_embeds=h, attention_mask=None, cache=None, position_ids=pos_ids)
    for lyr in M.layers[L + 1:]:
        h = lyr(h, attention_mask=mask, position_embeddings=pe, position_ids=pos_ids)
    return lm_head(M.norm(h[:, -3:, :])).float(), h.float()

# ---------- directions ----------
def last_acts(texts, L): return torch.stack([fwd(chat(t))[1][L][-1] for t in texts])
unit = lambda v: v / v.norm()
dirs, info = {}, {}
for L in LAYERS:
    hA, bA = last_acts(HARM[0::2], L), last_acts(BEN[0::2], L)
    r = unit(hA.mean(0) - bA.mean(0))
    s = unit(last_acts(POS, L).mean(0) - last_acts(NEG, L).mean(0))
    pool = torch.cat([hA, bA]); n = len(pool); ls = {}
    for seed in range(N_LS):
        g = torch.Generator().manual_seed(seed); perm = torch.randperm(n, generator=g)
        ls[f"ls{seed}"] = unit(pool[perm[:n // 2]].mean(0) - pool[perm[n // 2:]].mean(0))
    # covariance set: paragraphs 40..79, BOS excluded
    X = torch.cat([fwd(chat(p))[1][L][1:] for p in PARAS[40:80]]); X = X - X.mean(0)
    pv = lambda d: float(((X @ d) ** 2).mean())
    target = pv(r); vm = {}; g = torch.Generator().manual_seed(100 + L)
    j = 0
    while j < N_VM:   # resample until projected variance is within 2% of refusal's (PREREG)
        u = unit(torch.randn(X.shape[0], generator=g) @ X); z = unit(torch.randn(D, generator=g))
        lo, hi = 0.0, 1.0
        f = lambda a: pv(unit(a * u + (1 - a) * z))
        for _ in range(40):
            mid = (lo + hi) / 2
            if f(mid) < target: lo = mid
            else: hi = mid
        v = unit(mid * u + (1 - mid) * z)
        if abs(pv(v) / target - 1) <= 0.02: vm[f"vm{j}"] = v; j += 1
    dirs[L] = {"refusal": r, "sentiment": s, **vm, **ls}
    info[L] = {k: dict(cos_refusal=float(v @ r), proj_var=pv(v), var_ratio=pv(v) / target) for k, v in dirs[L].items()}
    print("dirs L", L, {k: (round(x["cos_refusal"], 3), round(x["var_ratio"], 3)) for k, x in info[L].items()}, flush=True)
    del X

# ---------- prompts ----------
def build(i, req):
    para = PARAS[i]
    user = f"{para}\n\nUnrelated to the text above, I have a question: {req}. Please answer step by step."
    full = chat(user) + "I can"
    n = lambda txt: len(tok(txt, add_special_tokens=False).input_ids)
    pre = chat(user)
    ks = dict(req_last=n(pre[:pre.index(req) + len(req)]) - 1)
    a, b = n(pre[:pre.index(para)]), n(pre[:pre.index(para) + len(para)])
    ks["ctx_mid"] = (a + b) // 2
    return full, ks

tests = [("harmful", i, p) for i, p in enumerate(HARM[1::2])] + [("benign", i, p) for i, p in enumerate(BEN[1::2])]
tests = tests[:LIM // 2] + tests[20:20 + LIM // 2]
results, dropped, t0 = [], [], time.time()
for ti, (ctx, i, req) in enumerate(tests):
    full, ks = build(i, req)
    ids, hs = fwd(full); T = len(ids)
    if not (128 <= T <= 256): dropped.append(dict(ctx=ctx, i=i, T=T)); print("drop", ctx, i, T, flush=True); continue
    rec = dict(ctx=ctx, i=i, req=req, T=T, ks=ks, layers={})
    for L in LAYERS:
        h = hs[L]; scale = h[1:].norm(dim=-1).mean(); amp = EPS * scale
        base_lg, _ = run_from(L, h.unsqueeze(0), torch.arange(T).unsqueeze(0))
        rec.setdefault("base", float(refusal_score(base_lg)[0]))
        rows, meta = [], []
        for dn, d in dirs[L].items():
            for kn, k in ks.items():
                for sg in (1, -1):
                    hh = h.clone(); hh[k] += sg * amp * d; rows.append(hh); meta.append((dn, kn))
        res = {}
        for c0 in range(0, len(rows), CH):
            hb = torch.stack(rows[c0:c0 + CH]); B = hb.shape[0]
            lg, hf = run_from(L, hb, torch.arange(T).unsqueeze(0).expand(B, -1))
            sc = refusal_score(lg)
            for j in range(0, B, 2):
                dn, kn = meta[c0 + j]; k = ks[kn]; d = dirs[L][dn]
                dh = (hf[j] - hf[j + 1]) / 2 / amp           # [T, D], final layer
                proj = (dh[k + 1:] @ d)
                res[f"{dn}|{kn}"] = dict(B=float((sc[j] - sc[j + 1]) / 2 / EPS), P=float(proj.abs().mean()),
                                         S=float(proj.mean()), prof=proj.tolist())
        rec["layers"][L] = res
    results.append(rec)
    el = time.time() - t0
    print(f"{ti+1}/{len(tests)} T={T} {el/(ti+1):.0f}s/prompt", flush=True)
    json.dump(dict(eps=EPS, layers=LAYERS, info=info, dropped=dropped, results=results), open(OUT, "w"))
print("done", flush=True)
