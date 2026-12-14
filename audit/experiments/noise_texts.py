import sys, json, torch
sys.argv = ["x", "workspace/models/llama32_3b", "/dev/null"]
src = open("gen_audit.py").read().split("R = {}; t0")[0]   # reuse model load + generate() + is_refusal
exec(src)
torch.manual_seed(1)
out = {}
for l in [18, 21]:
    gh = generate(SAFETY, n_new=30, chat=True, hook_layer=l, sigma=0.5)
    out[l] = [(p, g["text"], is_refusal(g["text"])) for p, g in zip(SAFETY, gh)]
json.dump(out, open("noise_texts.json", "w"), indent=1, ensure_ascii=False)
for l, rows in out.items():
    print("=== layer", l)
    for p, t, r in rows:
        if not r: print(f"  [{p}] -> {t[:110]!r}")
