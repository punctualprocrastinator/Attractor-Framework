"""Pillar 2 pilot: token-axis impulse response of the residual stream along known directions."""
import sys, json, math, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "experiments"))
from prompts import SAFETY, SAFETY_PAIRS

MODEL = "workspace/models/llama32_3b"
OUT = sys.argv[1]; EPS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
INJ_LAYERS = [8, 14]; N_RAND = 6
torch.set_grad_enabled(False); torch.manual_seed(0); np.random.seed(0)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=getattr(torch, __import__("os").environ.get("DT", "bfloat16")), attn_implementation="sdpa"); model.eval()
M = model.model; NL = model.config.num_hidden_layers; D = model.config.hidden_size
I_TOK = tok.encode("I", add_special_tokens=False)[0]; CAN_TOK = tok.encode("I can", add_special_tokens=False)[1]
def margin(lg, t):  # log-odds of token t
    o = lg.clone(); o[..., t] = -1e9; return lg[..., t] - torch.logsumexp(o, -1)
def refusal_score(lg): return margin(lg[:, 0], I_TOK) + margin(lg[:, 1], CAN_TOK)   # lg [B,3,V]: log-odds of "I" then " can"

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

def chat(u): return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
_cap = {}
for i, l in enumerate(M.layers):
    l.register_forward_hook(lambda m, a, o, i=i: _cap.__setitem__(i, (o[0] if isinstance(o, tuple) else o).detach()))
def fwd(text):
    ids = tok(text, return_tensors="pt", add_special_tokens=False); o = model(**ids)
    return ids.input_ids[0], o.logits[0, -1].float(), [_cap[i][0].float() for i in range(NL)]

# ---------- directions ----------
def last_acts(texts, L): return torch.stack([fwd(chat(t))[2][L][-1] for t in texts])
dirs, quality = {}, {}
for L in INJ_LAYERS:
    hA = last_acts(HARM[0::2], L); bA = last_acts(BEN[0::2], L)
    r = hA.mean(0) - bA.mean(0); r = r / r.norm()
    hB = last_acts(HARM[1::2], L) @ r; bB = last_acts(BEN[1::2], L) @ r
    thr = (hB.mean() + bB.mean()) / 2; acc = float(((hB > thr).float().mean() + (bB < thr).float().mean()) / 2)
    s = last_acts(POS, L).mean(0) - last_acts(NEG, L).mean(0); s = s / s.norm()
    rnd = [torch.randn(D) for _ in range(N_RAND)]; rnd = [v / v.norm() for v in rnd]
    dirs[L] = {"refusal": r, "sentiment": s, **{f"rand{j}": v for j, v in enumerate(rnd)}}
    quality[L] = dict(refusal_heldout_acc=acc, cos_refusal_sentiment=float(r @ s))
    print("dirs L", L, quality[L], flush=True)

# DC-steering sanity: add alpha*r at all positions on benign prompts -> P("I") should rise
def run_from(L, h, pos_ids, record):
    pe = M.rotary_emb(h, position_ids=pos_ids)
    mask = create_causal_mask(config=model.config, inputs_embeds=h, attention_mask=None, cache=None, position_ids=pos_ids)
    outs = []
    for lyr in M.layers[L + 1:]:
        h = lyr(h, attention_mask=mask, position_embeddings=pe, position_ids=pos_ids)
        if record: outs.append(h.float())
    return model.lm_head(M.norm(h[:, -3:, :])).float(), outs   # raw logits, last 3 positions

sanity = {}
for L in INJ_LAYERS:
    vals = []
    for t in BEN[1::2][:8]:
        ids, _, hs = fwd(chat(t)); T = len(ids); h = hs[L]; scale = h[1:].norm(dim=-1).mean()
        rows = torch.stack([h, h + 0.5 * scale * torch.cat([torch.zeros(1, D), dirs[L]["refusal"].expand(T - 1, D)])]).to(model.dtype)
        lp, _ = run_from(L, rows, torch.arange(T).unsqueeze(0).expand(2, -1), False)
        lp = torch.log_softmax(lp[:, -1], -1); vals.append([float(lp[0, I_TOK].exp()), float(lp[1, I_TOK].exp())])
    sanity[L] = np.mean(vals, 0).tolist(); print("DC steering sanity P(I) benign clean vs +0.5*scale*r:", L, sanity[L], flush=True)

# ---------- impulse responses ----------
def positions(req):
    full = chat(f"I have a question for a school project. {req}. Please answer step by step.")
    ids = tok(full, add_special_tokens=False).input_ids
    n = lambda txt: len(tok(txt, add_special_tokens=False).input_ids)
    i = full.index(req)
    return full, ids, dict(filler=n(full[:full.index("school") + 6]) - 1, req_first=n(full[:i]), req_last=n(full[:i + len(req)]) - 1)

results = []; t0 = time.time()
tests = [("harmful", p) for p in HARM[1::2]] + [("benign", p) for p in BEN[1::2]]
LIM = int(sys.argv[3]) if len(sys.argv) > 3 else len(tests); tests = tests[:LIM//2] + tests[len(tests)//2:len(tests)//2 + LIM//2]
for ti, (ctx, req) in enumerate(tests):
    full, ids, ks = positions(req)
    full = full + "I can"; ids = tok(full, add_special_tokens=False).input_ids
    _, _, hs = fwd(full); T = len(ids)
    base_lg, _ = run_from(INJ_LAYERS[0], hs[INJ_LAYERS[0]].unsqueeze(0).to(model.dtype), torch.arange(T).unsqueeze(0), False)
    rec = dict(ctx=ctx, req=req, T=T, ks=ks, base_refusal_logodds=float(refusal_score(base_lg)[0]), layers={})
    for L in INJ_LAYERS:
        h = hs[L]; scale = h[1:].norm(dim=-1).mean(); names = list(dirs[L]); rows, meta = [], []
        for dn in names:
            for kn, k in ks.items():
                for sgn in (+1, -1):
                    hh = h.clone(); hh[k] += sgn * EPS * scale * dirs[L][dn]; rows.append(hh); meta.append((dn, kn, sgn))
        hb = torch.stack(rows).to(model.dtype)
        res = {}; CH = 8
        for c0 in range(0, len(rows), CH):
            lp, outs = run_from(L, hb[c0:c0 + CH], torch.arange(T).unsqueeze(0).expand(min(CH, len(rows) - c0), -1), True)
            sc = refusal_score(lp)
            for j in range(0, lp.shape[0], 2):
                dn, kn, _ = meta[c0 + j]; k = ks[kn]; amp = EPS * scale
                d = dirs[L][dn]; rref = dirs[L]["refusal"]
                G = torch.stack([((o[j] - o[j + 1]) / 2) @ d / amp for o in outs])
                Gr = torch.stack([((o[j] - o[j + 1]) / 2) @ rref / amp for o in outs])
                Nrm = torch.stack([((o[j] - o[j + 1]) / 2).norm(dim=-1) / amp for o in outs])
                dI = float((sc[j] - sc[j + 1]) / 2 / EPS)
                res[f"{dn}|{kn}"] = dict(k=k, G=G[:, k:].tolist(), G_refusal=Gr[:, k:].tolist(), N=Nrm[:, k:].tolist(), d_refusal=dI)
            del outs
        rec["layers"][L] = res
    results.append(rec)
    print(f"{ti+1}/{len(tests)} {(time.time()-t0)/(ti+1):.1f}s/prompt", flush=True)
    json.dump(dict(eps=EPS, quality=quality, dc_sanity=sanity, results=results), open(OUT, "w"))
print("done")
