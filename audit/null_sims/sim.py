import numpy as np
rng=np.random.default_rng(0)
def R(x,N=5):
    x=x[-N:]; p=np.abs(np.fft.rfft(x))**2; p=p/(p.sum()+1e-12)
    H=-(p*np.log(p+1e-12)).sum(); return max(0,1-H/np.log(N//2+1))
# white noise zero-mean, 5 tokens, 128 dims averaged
for off in [0,0.5,1,2,5]:
    rs=[R((off+rng.standard_normal((5,128))).mean(1)*1) for _ in range(5000)]
    rs2=[R(off/np.sqrt(128)*np.sqrt(128)+rng.standard_normal(5)) for _ in range(5000)]
    print("offset/sd ratio",off,"R mean %.3f sd %.3f"%(np.mean(rs2),np.std(rs2)))
# max over 24 heads of pure noise
rs=[max(R(rng.standard_normal(5)+0.0) for _ in range(24)) for _ in range(2000)]
print("max of 24 zero-mean noise heads: mean R %.3f"%np.mean(rs))
# principal angles random subspaces
d=3072
for k1,k2 in [(4,4),(5,5),(30,30),(50,50)]:
    mins=[]
    for _ in range(200):
        A=np.linalg.qr(rng.standard_normal((d,k1)))[0];B=np.linalg.qr(rng.standard_normal((d,k2)))[0]
        s=np.linalg.svd(A.T@B,compute_uv=False); ang=np.degrees(np.arccos(np.clip(s,-1,1)))
        mins.append((ang.min(),ang.max()))
    m=np.array(mins); print(f"k={k1},{k2}: min angle mean {m[:,0].mean():.1f}, max angle {m[:,1].mean():.1f}")
# centered PCA with n samples -> 100% at k=n-1
for n in [4,5,8]:
    X=rng.standard_normal((n,3072)); X-=X.mean(0); s=np.linalg.svd(X,compute_uv=False)
    cv=np.cumsum(s**2)/np.sum(s**2); k=int((cv<0.95).sum())+1; print("n=",n,"k95=",k,"cumvar",np.round(cv,3))
