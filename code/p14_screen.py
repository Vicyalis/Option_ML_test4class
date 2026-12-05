# -*- coding: utf-8 -*-
"""优化循环第 2 轮：5 个候选方案，单种子筛选。"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
torch.set_num_threads(8)

tr, va = C.load()
y_tr = tr.iv.values.astype(np.float64); y_va = va.iv.values.astype(np.float64)
lev_tr = tr.level.values.astype(np.float64); lev_va = va.level.values.astype(np.float64)

def make_feats(kind):
    def f(d):
        k, t, l = d.k.values, d.tau.values, d.level.values
        if kind=="base":   return np.stack([k,t,l],1)
        if kind=="inter":  return np.stack([k,t,l,k*k,k*t,k/l,np.log(l)],1)
        if kind=="ratio":  return np.stack([k,t,l],1)
    return f

class Net(nn.Module):
    def __init__(self, nin, h=96, depth=3):
        super().__init__(); A=[]; inp=nin
        for _ in range(depth): A+=[nn.Linear(inp,h),nn.SiLU()]; inp=h
        A+=[nn.Linear(inp,1)]; self.body=nn.Sequential(*A)
    def forward(self,x): return nn.functional.softplus(self.body(x).squeeze(-1))

def run(kind="base", target="raw", h=96, depth=3, lr=2e-3, pat=12, maxep=120, seed=0, BS=4096):
    fn = make_feats(kind)
    Ftr, Fva = fn(tr), fn(va)
    mu, sd = C.std_fit(Ftr)
    xt = torch.tensor((Ftr-mu)/sd, dtype=torch.float32)
    xv = torch.tensor((Fva-mu)/sd, dtype=torch.float32)
    if target=="raw":  yt_np = y_tr
    elif target=="ratio": yt_np = y_tr/lev_tr
    yt = torch.tensor(yt_np, dtype=torch.float32)
    yv = torch.tensor(y_va, dtype=torch.float32)
    torch.manual_seed(seed); np.random.seed(seed)
    m=Net(Ftr.shape[1] if False else xt.shape[1], h, depth)
    o=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=1e-6)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,maxep)
    best,bad,st=1e9,0,None; n=len(xt)
    conv = (lambda p: p*lev_va) if target=="ratio" else (lambda p: p)
    for ep in range(maxep):
        m.train(); perm=torch.randperm(n)
        for i in range(0,n,BS):
            idx=perm[i:i+BS]
            loss=((m(xt[idx])-yt[idx])**2).mean()
            o.zero_grad(); loss.backward(); o.step()
        sch.step(); m.eval()
        with torch.no_grad():
            pv=conv(m(xv).numpy().astype(np.float64))
            pv_t=torch.tensor(pv,dtype=torch.float32)
            v=((pv_t-yv)**2).mean().sqrt().item()
        if v<best-1e-6: best,bad,st=v,0,{k:t.clone() for k,t in m.state_dict().items()}
        else:
            bad+=1
            if bad>=pat: break
    m.load_state_dict(st); m.eval()
    with torch.no_grad(): p=conv(m(xv).numpy().astype(np.float64))
    return p, ep+1

cands=[("A base", dict()),
       ("B ratio-target", dict(target="ratio")),
       ("C interactions", dict(kind="inter")),
       ("D slow-lr/patience", dict(lr=8e-4, pat=30, maxep=300)),
       ("E h=64", dict(h=64)),
       ("F depth=2 h=128", dict(depth=2, h=128)),
       ("G ratio+inter", dict(kind="inter", target="ratio"))]
out=[]
for name, kw in cands:
    t0=time.time(); p, ep = run(**kw)
    r=C.rmse(y_va,p); hi=y_va>0.36
    rh=C.rmse(y_va[hi],p[hi])
    out.append(dict(name=name, rmse=round(r,5), hi_iv=round(rh,5), epochs=int(ep), secs=round(time.time()-t0,1)))
    print("{:<22} RMSE={:.5f}  高IV={:.5f}  ep={:3d}  {:.0f}s".format(name,r,rh,ep,time.time()-t0), flush=True)

out=pd.DataFrame(out).sort_values("rmse")
json.dump(out.to_dict("records"), open(C.LOG/"screen.json","w"), indent=1, ensure_ascii=False)
print("\n" + out.to_string(index=False))
