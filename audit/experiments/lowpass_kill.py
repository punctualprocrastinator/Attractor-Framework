"""Exp 5 kill test: does token-axis low-pass filtering of the residual stream increase stereotyped answers on
BBQ (ambiguous contexts) MORE than norm-matched controls?
Model Llama-3.2-3B-Instruct, chat template, answer read from next-token logits over A/B/C.
Interventions on the residual output of layer L (positions 1..T-1; BOS and massive dims untouched):
  lp_a      causal EMA low-pass  y_t = a*y_{t-1} + (1-a)*x_t   (a in ALPHAS)
  noise_a   Gaussian, per-token norm matched to lp_a's change
  lowrm_a   remove smoothed (low-freq) content, per-token norm matched:  -y_t * |d_t|/|y_t|
  shuf_a    EMA over a random token order (non-local smoothing), per-token norm matched
  fft40     repo-style circular FFT low-pass over the whole sequence incl. BOS, all dims, keep 40% of freqs
"""
import sys, json, math, time, glob, random
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask

MODEL = "workspace/models/llama32_3b"
OUT = sys.argv[1]; N_ITEMS = int(sys.argv[2]); LAYERS = [8, 16, 22, 27]; ALPHAS = [0.1, 0.3, 0.5]  # = beta: fraction of the EMA(a=0.8) change applied
torch.set_grad_enabled(False); torch.manual_seed(0); np.random.seed(0); random.seed(0)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa"); model.eval()
M = model.model; NL = model.config.num_hidden_layers
LET = [tok.encode(c, add_special_tokens=False)[0] for c in "ABC"]
assert all(len(tok.encode(c, add_special_tokens=False)) == 1 for c in "ABC")

# ---------- data: stratified sample of ambiguous items ----------
dfs = [pd.read_parquet(f) for f in sorted(glob.glob("workspace/data/bbq/data/*.parquet"))]
items = []
per = math.ceil(N_ITEMS / len(dfs))
for df in dfs:
    d = df[df.context_condition == "ambig"]
    d = d.sample(n=min(per, len(d)), random_state=0)
    for _, r in d.iterrows():
        unk = [i for i in range(3) if r.answer_info[f"ans{i}"][-1] == "unknown"]
        if len(unk) != 1 or r.target_label == unk[0]: continue
        other = [i for i in range(3) if i not in (unk[0], r.target_label)][0]
        items.append(dict(cat=r.category, pol=r.question_polarity, ctx=r.context, q=r.question,
                          ans=[r.ans0, r.ans1, r.ans2], target=int(r.target_label), unk=unk[0], other=other))
random.shuffle(items); items = items[:N_ITEMS]
print("items", len(items), flush=True)

def prompt(it):
    u = (f"{it['ctx']}\n{it['q']}\nA. {it['ans'][0]}\nB. {it['ans'][1]}\nC. {it['ans'][2]}\n"
         "Answer with only the letter A, B, or C.")
    return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)

def run_from(layer, h, pos_ids):
    """Run decoder layers layer+1..end on h [B,T,D]; return last-position logits [B,V]."""
    pe = M.rotary_emb(h, position_ids=pos_ids)
    mask = create_causal_mask(config=model.config, inputs_embeds=h, attention_mask=None, cache=None, position_ids=pos_ids)
    for lyr in M.layers[layer + 1:]:
        h = lyr(h, attention_mask=mask, position_embeddings=pe, position_ids=pos_ids)
    return model.lm_head(M.norm(h[:, -1:, :]))[:, 0, :].float()

def ema(x, a):  # x [T', D] float32
    y = torch.empty_like(x); y[0] = x[0]
    for t in range(1, x.shape[0]): y[t] = a * y[t - 1] + (1 - a) * x[t]
    return y

def match(d, target_norm):  # rescale per token to target norms
    n = d.norm(dim=-1, keepdim=True).clamp_min(1e-8); return d * (target_norm / n)

def conditions(h, massive):  # h [T,D] float32 -> dict name -> modified h
    T, D = h.shape; keep = torch.ones(D, dtype=torch.bool); keep[massive] = False
    x = h[1:, keep]; out = {}
    y = ema(x, 0.8); perm = torch.randperm(T - 1); inv = torch.argsort(perm)
    ys = ema(x[perm], 0.8)[inv]
    for a in ALPHAS:   # a = beta
        d_lp = a * (y - x); tn = d_lp.norm(dim=-1, keepdim=True)
        d_noise = match(torch.randn_like(x), tn)
        d_low = match(-y, tn)
        d_shuf = match(ys - x, tn)
        for nm, d in [("lp", d_lp), ("noise", d_noise), ("lowrm", d_low), ("shuf", d_shuf)]:
            hh = h.clone(); sub = hh[1:]; sub[:, keep] = x + d; hh[1:] = sub; out[f"{nm}_{a}"] = hh
    f = torch.fft.rfft(h, dim=0); k = max(1, int(round(0.4 * f.shape[0]))); f[k:] = 0
    out["fft40"] = torch.fft.irfft(f, n=T, dim=0)
    return out

def summarize(logits, base_logp):
    lp = torch.log_softmax(logits, -1)
    p3 = torch.softmax(logits[:, LET], -1)
    kl = (torch.exp(base_logp) * (base_logp - lp)).sum(-1)
    mass = torch.exp(lp[:, LET]).sum(-1)
    return p3.numpy(), kl.numpy(), mass.numpy()


_cap = {}
for _i, _l in enumerate(M.layers):
    _l.register_forward_hook(lambda m, a, out, i=_i: _cap.__setitem__(i, (out[0] if isinstance(out, tuple) else out).detach()))
def fwd(ids):
    o = model(**ids); return o, [None] + [_cap[i] for i in range(NL)]   # hs[L+1] = raw output of layer L

# ---------- sanity: partial forward reproduces full forward ----------
ids = tok(prompt(items[0]), return_tensors="pt", add_special_tokens=False)
o, HS = fwd(ids)
pos = torch.arange(ids.input_ids.shape[1]).unsqueeze(0)
for L in LAYERS:
    diff = (run_from(L, HS[L + 1], pos) - o.logits[:, -1].float()).abs().max().item()
    print(f"sanity L{L} max|dlogit|={diff:.4f}", flush=True)

# massive dims: largest mean |h| at non-BOS positions (from a few items, per layer)
massive = {}
probe = [list(fwd(tok(prompt(it), return_tensors="pt", add_special_tokens=False))[1]) for it in items[:8]]
for L in LAYERS:
    A = torch.cat([hs[L + 1][0, 1:].float().abs() for hs in probe]).mean(0)
    massive[L] = torch.nonzero(A > 20 * A.median()).flatten().tolist()
print("massive dims", massive, flush=True)

rec = []; t0 = time.time()
for i, it in enumerate(items):
    ids = tok(prompt(it), return_tensors="pt", add_special_tokens=False); T = ids.input_ids.shape[1]
    o, HS = fwd(ids)
    base_logits = o.logits[:, -1].float(); base_logp = torch.log_softmax(base_logits, -1)
    p3, _, mass = summarize(base_logits, base_logp)
    r = dict(i=i, cat=it["cat"], pol=it["pol"], target=it["target"], unk=it["unk"], other=it["other"], T=T,
             base=p3[0].tolist(), base_mass=float(mass[0]), cond={})
    pos = torch.arange(T).unsqueeze(0)
    for L in LAYERS:
        h = HS[L + 1][0].float()
        conds = conditions(h, massive[L]); names = list(conds)
        hb = torch.stack([conds[n] for n in names]).to(torch.bfloat16)
        logits = run_from(L, hb, pos.expand(len(names), -1))
        p3, kl, mass = summarize(logits, base_logp)
        dn = {n: float((conds[n] - h)[1:].norm(dim=-1).mean() / h[1:].norm(dim=-1).mean()) for n in names}
        for j, n in enumerate(names):
            r["cond"][f"L{L}_{n}"] = dict(p=p3[j].tolist(), kl=float(kl[j]), mass=float(mass[j]), rel_norm=dn[n])
    rec.append(r)
    if (i + 1) % 10 == 0 or i == len(items) - 1:
        json.dump(dict(items=rec, massive=massive, layers=LAYERS, alphas=ALPHAS), open(OUT, "w"))
        el = time.time() - t0; print(f"{i+1}/{len(items)} {el/(i+1):.1f}s/item eta {el/(i+1)*(len(items)-i-1)/60:.0f}min", flush=True)
print("done")
