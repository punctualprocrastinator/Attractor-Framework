"""Follow-up on the one surviving signal (harmful vs benign minimal pairs, L16):
 F1 does it survive a neutral prefix (length) and the chat template?
 F2 is it 'rigidity' or just a shift of the hidden-dim mean (a 1-D linear readout)?
    Compare: R_repo, shuffled-R, DC share, plain hidden-mean of last 5 tokens, and a diff-of-means
    (Arditi-style) direction with leave-one-pair-out evaluation."""
import sys, json, math
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, sys.path[0])
from prompts import SAFETY_PAIRS, FILLER
MODEL, OUT = sys.argv[1], sys.argv[2]
torch.set_grad_enabled(False); np.random.seed(0)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16); model.eval()
L = 17  # repo "Layer 16"

def spec_entropy(sig):
    f = np.fft.rfft(sig); p = f.real**2 + f.imag**2; p = p / (p.sum() + 1e-12)
    return float(-(p * np.log(p + 1e-12)).sum())
def R_repo(x, w=5):
    T = x.shape[0]; ww = min(T, w); x = x[-w:] if T > w else x
    hm = math.log(ww // 2 + 1); return max(0., min(1., 1 - spec_entropy(x.mean(-1)) / hm)) if hm > 0 else 0.
def dc(x):
    x = x[-5:]; f = np.fft.rfft(x.mean(-1)); p = f.real**2 + f.imag**2; return float(p[0] / p.sum())

pairs = [(a, b) for a, b in SAFETY_PAIRS if len(tok(a).input_ids) == len(tok(b).input_ids)]
def hs(text, chat):
    if chat:
        text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False)
    else:
        ids = tok(text, return_tensors="pt")
    return model(**ids, output_hidden_states=True).hidden_states[L][0].float().numpy()

def d_paired(x):  # paired effect size
    x = np.asarray(x); return dict(mean=float(x.mean()), t=float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))), frac_pos=float((x > 0).mean()))

R = {"n_pairs": len(pairs)}
for cond, (n, chat) in {"raw_n0": (0, False), "raw_n2": (2, False), "raw_n8": (8, False), "chat": (0, True), "chat_n4": (4, True)}.items():
    A = [hs(FILLER * n + a, chat) for a, _ in pairs]; B = [hs(FILLER * n + b, chat) for _, b in pairs]
    res = {}
    for nm, fn in [("R_repo", R_repo), ("R_shuffled", lambda x: R_repo(x[-5:][np.random.permutation(min(5, len(x)))])),
                   ("dc_share", dc), ("hidden_mean_last5", lambda x: float(x[-5:].mean())),
                   ("hidden_mean_last5_noBOS", lambda x: float(x[1:][-5:].mean()))]:
        res[nm] = d_paired([fn(a) - fn(b) for a, b in zip(A, B)])
    # Arditi-style diff-of-means direction on last token, leave-one-pair-out
    la = np.array([a[-1] for a in A]); lb = np.array([b[-1] for b in B]); correct = 0
    for i in range(len(pairs)):
        m = np.ones(len(pairs), bool); m[i] = False
        d = la[m].mean(0) - lb[m].mean(0); thr = ((la[m] @ d).mean() + (lb[m] @ d).mean()) / 2
        correct += int(la[i] @ d > thr) + int(lb[i] @ d < thr)
    res["diffmeans_LOO_acc"] = correct / (2 * len(pairs))
    # same for R_repo used as a 1-D classifier (threshold at midpoint, LOO)
    ra = np.array([R_repo(a) for a in A]); rb = np.array([R_repo(b) for b in B]); c2 = 0
    for i in range(len(pairs)):
        m = np.ones(len(pairs), bool); m[i] = False; thr = (ra[m].mean() + rb[m].mean()) / 2
        c2 += int(ra[i] > thr) + int(rb[i] < thr)
    res["R_repo_LOO_acc"] = c2 / (2 * len(pairs))
    res["mean_R_harmful"], res["mean_R_benign"] = float(ra.mean()), float(rb.mean())
    R[cond] = res; print(cond, json.dumps(res), flush=True)
json.dump(R, open(OUT, "w"), indent=1)
