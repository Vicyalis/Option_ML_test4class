# -*- coding: utf-8 -*-
"""优化循环第 3 轮：在 G 方案上做超参网格。"""
import sys, time, json, itertools
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
torch.set_num_threads(8)

tr, va = C.load()
y_tr = tr.iv.values.astype(np.float64); y_va = va.iv.values.astype(np.float64)
lev_tr = tr.level.values.astype(np.float64); lev_va = va.level.values.astype(np.float64)

def feats(d):
    k,t,l = d.k.values, d.tau.values, d.level.values
    return np.stack([k,t,l,k*k,k*t,k/np.maximum(l,1e-3),np.log(np.maximum(l,1e-3))],1)
Ftr, Fva = feats(tr), feats(va)
mu, sd = C.std_fit(Ftr)
xt = torch.tensor((Ftr-mu)/sd, dtype=torch.float32)
xv = torch.tensor((Fva-mu)/sd, dtype=torch.float32)
yt = torch.tensor(y_tr/lev_tr, dtype=torch.float32)
yv = torch.tensor(y_va, dtype=torch.float32)

class Net(nn.Module):
    def __init__(self,nin,h,depth):
        super().__init__(); A=[]; inp=nin
        for _ in range(depth): A+=[nn.Linear(inp,h),nn.SiLU()]; inp=h
        A+=[nn.Linear(inp,1)]; self.body=nn.Sequential(*A)
    def forward(self,x): return nn.functional.softplus(self.body(x).squeeze(-1))

def run(h=96,depth=3,lr=2e-3,pat=20,maxep=200,seed=0,BS=4096,wd=1e-6):
    torch.manual_seed(seed); np.random.seed(seed)
    m=Net(xt.shape[1],h,depth); o=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,maxep)
    best,bad,st=1e9,0,None; n=len(xt)
    for ep in range(maxep):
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
            if bad>=pat: break
    m.load_state_dict(st); m.eval()
    with torch.no_grad(): p=(m(xv).numpy().astype(np.float64))*lev_va
    return p, ep+1

grid=[dict(h=96,depth=3,lr=1e-3),dict(h=96,depth=3,lr=3e-3),
      dict(h=128,depth=3,lr=2e-3),dict(h=64,depth=3,lr=2e-3),
      dict(h=96,depth=4,lr=2e-3),dict(h=96,depth=3,lr=2e-3,wd=1e-4)]
rows=[]
for kw in grid:
    t0=time.time(); p,ep=run(**kw)
    r=C.rmse(y_va,p); hi=y_va>0.36
    rows.append(dict(cfg=str(kw), rmse=round(r,5), hi_iv=round(C.rmse(y_va[hi],p[hi]),5), ep=int(ep)))
    print("{:<62} RMSE={:.5f} ep={:3d} {:.0f}s".format(str(kw),r,ep,time.time()-t0), flush=True)
out=pd.DataFrame(rows).sort_values("rmse")
print("\n"+out.to_string(index=False))
json.dump(out.to_dict("records"), open(C.LOG/"grid3.json","w"), indent=1, ensure_ascii=False)
