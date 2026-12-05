# -*- coding: utf-8 -*-
"""最终模型：G + wd=1e-4，3 种子集成，bootstrap 对比 poly3。"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
torch.set_num_threads(8)

tr, va = C.load()
unds=C.underlyings(tr)
y_tr=tr.iv.values.astype(np.float64); y_va=va.iv.values.astype(np.float64)
lev_tr=tr.level.values.astype(np.float64); lev_va=va.level.values.astype(np.float64)
def feats(d):
    k,t,l=d.k.values,d.tau.values,d.level.values
    return np.stack([k,t,l,k*k,k*t,k/np.maximum(l,1e-3),np.log(np.maximum(l,1e-3))],1)
Ftr,Fva=feats(tr),feats(va); mu,sd=C.std_fit(Ftr)
xt=torch.tensor((Ftr-mu)/sd,dtype=torch.float32); xv=torch.tensor((Fva-mu)/sd,dtype=torch.float32)
yt=torch.tensor(y_tr/lev_tr,dtype=torch.float32); yv=torch.tensor(y_va,dtype=torch.float32)

class Net(nn.Module):
    def __init__(self,nin,h=96,depth=3):
        super().__init__(); A=[]; inp=nin
        for _ in range(depth): A+=[nn.Linear(inp,h),nn.SiLU()]; inp=h
        A+=[nn.Linear(inp,1)]; self.body=nn.Sequential(*A)
    def forward(self,x): return nn.functional.softplus(self.body(x).squeeze(-1))

def run(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m=Net(xt.shape[1]); o=torch.optim.Adam(m.parameters(),lr=2e-3,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,200)
    best,bad,st=1e9,0,None; n=len(xt); BS=4096
    for ep in range(200):
        m.train(); perm=torch.randperm(n)
        for i in range(0,n,BS):
            idx=perm[i:i+BS]
            loss=((m(xt[idx])-yt[idx])**2).mean()
            o.zero_grad(); loss.backward(); o.step()
        sch.step(); m.eval()
        with torch.no_grad():
            pv=(m(xv).numpy().astype(np.float64))*lev_va
            v=((torch.tensor(pv,dtype=torch.float32)-yv)**2).mean().sqrt().item()
        if v<best-1e-6: best,bad,st=v,0,{k:t.clone() for k,t in m.state_dict().items()}
        else:
            bad+=1
            if bad>=20: break
    m.load_state_dict(st); m.eval()
    with torch.no_grad(): return (m(xv).numpy().astype(np.float64))*lev_va, ep+1, m

preds=[]; eps=[]
for s in (0,1,2):
    p,e,_=run(s); preds.append(p); eps.append(e)
    print("seed {}: RMSE={:.5f} ep={}".format(s, C.rmse(y_va,p), e), flush=True)
P=np.mean(preds,0)
final=C.rmse(y_va,P)
print("\n集成(3 seeds) RMSE = {:.5f}".format(final))

pf=PolynomialFeatures(3,include_bias=False).fit(Ftr); ps=StandardScaler().fit(pf.transform(Ftr))
oh=lambda g: np.column_stack([(g.underlying.values==u).astype(float) for u in unds])
mp=LinearRegression().fit(np.hstack([ps.transform(pf.transform(Ftr)),oh(tr)]), y_tr)
poly=mp.predict(np.hstack([ps.transform(pf.transform(Fva)),oh(va)]))
print("poly3 RMSE        = {:.5f}".format(C.rmse(y_va,poly)))

rng=np.random.default_rng(42); n=len(y_va); d=[]
for _ in range(1000):
    i=rng.integers(0,n,n)
    d.append(C.rmse(y_va[i],P[i])-C.rmse(y_va[i],poly[i]))
d=np.array(d)
print("\nbootstrap: diff mean={:+.5f}  95%CI=[{:+.5f},{:+.5f}]  P(MLP better)={:.3f}".format(
    d.mean(), np.percentile(d,2.5), np.percentile(d,97.5), (d<0).mean()))

hi=y_va>0.36
print("高IV段: MLP={:.5f}  poly3={:.5f}".format(C.rmse(y_va[hi],P[hi]), C.rmse(y_va[hi],poly[hi])))
json.dump(dict(rmse_mlp=float(final), rmse_poly=float(C.rmse(y_va,poly)),
               diff=float(d.mean()), ci=[float(np.percentile(d,2.5)),float(np.percentile(d,97.5))],
               p_better=float((d<0).mean()), epochs=eps,
               rmse_hi_mlp=float(C.rmse(y_va[hi],P[hi])), rmse_hi_poly=float(C.rmse(y_va[hi],poly[hi]))),
          open(C.LOG/"final_model.json","w"), indent=1)
np.save(C.PROC/"val_pred_final.npy", P)
