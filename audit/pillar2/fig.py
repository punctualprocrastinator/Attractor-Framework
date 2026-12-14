import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open("f32_eps05.json"))["results"]; RAND=[f"rand{i}" for i in range(6)]
C={"refusal":"#f47230","sentiment":"#257de0","random":"#8a8a8a"}
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","lines.linewidth":2})
def arr(L,d,k,key="G"): return [np.array(r["layers"][L][f"{d}|{k}"][key]) for r in R]
def mean_abs_down(L,d,k,layer): return np.mean([np.abs(a[layer,1:]).mean() for a in arr(L,d,k)])
fig,ax=plt.subplots(1,4,figsize=(16,4.2),dpi=150)
a=ax[0]
for L,ls in [("8","-"),("14","--")]:
    nl=len(R[0]["layers"][L]["refusal|req_last"]["G"])
    for c in C:
        ds=[c] if c!="random" else RAND
        y=[np.mean([mean_abs_down(L,d,"req_last",l) for d in ds]) for l in range(nl)]
        a.plot(range(int(L)+1,int(L)+1+nl),y,color=C[c],ls=ls,label=f"{c}, pulse at layer {L}")
a.set(title="A. Spread to later tokens, by layer\n(pulse at last request token)",xlabel="Layer where response is read",ylabel="mean |response| on later tokens\n(fraction of pulse)")
a.legend(frameon=False,fontsize=7)
a=ax[1]
for c in C:
    ds=[c] if c!="random" else RAND
    rows=np.array([np.abs(x[-1,1:13]) for d in ds for x in arr("8",d,"filler") if x.shape[1]>=13])
    a.plot(range(1,13),rows.mean(0),color=C[c],marker="o",ms=4,label=c)
a.set(title="B. Response vs distance from pulse\n(layer-8 pulse, read at final layer)",xlabel="Tokens after the pulse (Δt)",ylabel="mean |response|"); a.legend(frameon=False,fontsize=8)
a=ax[2]
for c in C:
    ds=[c] if c!="random" else RAND
    sp=np.mean([np.abs(np.fft.rfft(np.mean([x[-1,1:17] for x in arr("8",d,"filler") if x.shape[1]>=17],0))) for d in ds],0)
    a.plot(np.arange(len(sp))/16,sp,color=C[c],marker="o",ms=4,label=c)
a.set(title="C. Spectrum of the Δt-response (layer 8)\nrefusal: low-pass; sentiment: band-pass",xlabel="Frequency (cycles per token)",ylabel="|FFT| of mean signed response"); a.legend(frameon=False,fontsize=8)
a=ax[3]; ks=["filler","req_first","req_last"]; w=0.13; x=np.arange(3)
for i,(L,ctx) in enumerate([("8","harmful"),("8","benign"),("14","harmful"),("14","benign")]):
    v=[np.mean([r["layers"][L][f"refusal|{k}"]["d_refusal"] for r in R if r["ctx"]==ctx]) for k in ks]
    rv=[np.mean([abs(r["layers"][L][f"{d}|{k}"]["d_refusal"]) for r in R if r["ctx"]==ctx for d in RAND]) for k in ks]
    col=["#f47230","#f9b48a","#6a4ce2","#b3a5f0"][i]
    a.bar(x+(i-1.5)*w*1.6,v,width=w*1.5,color=col,label=f"refusal pulse, layer {L}, {ctx}")
a.axhline(0,color="#666",lw=1)
a.set(title="D. Effect on refusal (log-odds per unit pulse)\nrandom directions: |effect| ≤ 0.3",xticks=x,xticklabels=["filler token","first request\ntoken","last request\ntoken"],ylabel="d(refusal log-odds) / ε")
a.legend(frameon=False,fontsize=7)
fig.suptitle("Pillar 2 pilot: token-axis impulse responses in Llama-3.2-3B-Instruct (float32, linear regime verified: ε×2 → slope 1.00). 40 held-out prompts.",fontsize=10)
fig.tight_layout(); fig.savefig("fig_pillar2_pilot.png"); print("ok")
