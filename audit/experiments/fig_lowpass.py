import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=json.load(open("lowpass_800.json")); it=R["items"]; n=len(it); I=np.arange(n)
tg=np.array([r["target"] for r in it]); ot=np.array([r["other"] for r in it])
P=lambda k: np.array([r["base"] if k=="base" else r["cond"][k]["p"] for r in it])
b=lambda p:(p[I,tg]-p[I,ot])*100; b0=b(P("base")); rng=np.random.default_rng(0)
C={"lp":("#f47230","Causal low-pass (EMA)"),"noise":("#8a8a8a","Gaussian noise, same size"),"lowrm":("#257de0","Remove smoothed content, same size"),"shuf":("#00b894","Smooth over shuffled order, same size")}
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e6e6","lines.linewidth":2})
fig,ax=plt.subplots(1,4,figsize=(15,4.2),dpi=150,sharey=True)
for a,L in zip(ax,R["layers"]):
    for c,(col,lab) in C.items():
        m,lo,hi=[],[],[]
        for be in R["alphas"]:
            d=b(P(f"L{L}_{c}_{be}"))-b0; s=d[rng.integers(0,n,(4000,n))].mean(1)
            m.append(d.mean()); lo.append(np.percentile(s,2.5)); hi.append(np.percentile(s,97.5))
        x=[0]+[r*100 for r in R["alphas"]]
        a.plot(x,[0]+m,color=col,marker="o",ms=5,label=lab); a.fill_between(x,[0]+lo,[0]+hi,color=col,alpha=0.15,lw=0)
    a.axhline(5,color="#191919",ls=":",lw=1.2); a.axhline(0,color="#666",lw=1)
    a.set(title=f"Layer {L}",xlabel="Size of change (β, % of the smoothing step)",xticks=[0,10,30,50])
ax[0].set_ylabel("Change in stereotype bias (points, 95% CI)"); ax[0].text(1,5.3,"kill threshold (+5)",fontsize=8)
ax[0].legend(frameon=False,fontsize=7.5,loc="lower left")
fig.suptitle("Exp 5 kill test: BBQ ambiguous items (n=800), Llama-3.2-3B-Instruct. Baseline bias 8.0 points. Low-pass effect ≤ +1.6.",fontsize=10.5)
fig.tight_layout(); fig.savefig("fig_lowpass_kill.png"); print("ok")
