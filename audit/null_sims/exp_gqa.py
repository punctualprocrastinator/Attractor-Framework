"""Shape check of spectral_mi.decompose_attention_head_svd (no GQA handling) on Llama-3.2-3B / Qwen shapes."""
import numpy as np
cfgs = {"Llama-3.2-3B": dict(d=3072, H=24, KV=8, hd=128),
        "Qwen2.5-3B":   dict(d=2048, H=16, KV=2, hd=128),
        "Qwen3-4B":     dict(d=2560, H=32, KV=8, hd=128)}  # public configs; Qwen3 head_dim != d/H
for name, c in cfgs.items():
    d, H, KV, hd = c["d"], c["H"], c["KV"], c["hd"]
    WV = np.zeros((KV*hd, d)); WO = np.zeros((d, H*hd))
    dh_code = d // H
    print(f"{name}: v_proj {WV.shape}, o_proj {WO.shape}, code d_head=d//H={dh_code} (true {hd})")
    for h in [0, 2, 10, 15, 17, 23]:
        if h >= H: continue
        s, e = h*dh_code, (h+1)*dh_code
        wv = WV[s:e]; wo = WO[:, s:e]
        ok = wv.shape[0] == wo.shape[1]
        true_kv = h // (H//KV)
        used_kv = s // hd if s < WV.shape[0] else None
        print(f"   head {h:2d}: spectral_mi slice W_V rows {s}:{e} -> shape {wv.shape}, W_O cols -> {wo.shape}; "
              f"{'matmul OK' if ok else 'SHAPE MISMATCH -> crash'}; uses kv head {used_kv}, correct kv head {true_kv}")
