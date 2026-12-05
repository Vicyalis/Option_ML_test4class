# -*- coding: utf-8 -*-
"""MLP 快速调参 + 与 SVI 同子集公平对比。"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
torch.set_num_threads(8)

tr, va = C.load()
unds = C.underlyings(tr); umap={u:i for i,u in enumerate(unds)}
Ftr = np.stack([tr.k,tr.tau,tr.level],1); Fva = np.stack([va.k,va.tau,va.level],1)
mu, sd = C.std_fit(Ftr)
xtr = torch.tensor((Ftr-mu)/sd, dtype=torch.float32); utr = torch.tensor(tr.underlying.map(umap).values)
ytr = torch.tensor(tr.iv.values, dtype=torch.float32)
xva = torch.tensor((Fva-mu)/sd, dtype=torch.float32); uva = torch.tensor(va.underlying.map(umap).values)
yva = torch.tensor(va.iv.values, dtype=torch.float32)

class Net(nn.Module):
    def __init__(self, n, h, depth, emb=4):
        super().__init__()
        self.emb = nn.Embedding(n, emb)
        layers=[]; inp=3+emb
        for _ in range(depth):
            layers += [nn.Linear(inp,h), nn.SiLU()]; inp=h
        layers += [nn.Linear(inp,1)]
        self.body = nn.Sequential(*layers)
    def forward(self,x,u):
        return nn.functional.softplus(self.body(torch.cat([x,self.emb(u)],-1)).squeeze(-1))

def run(h=96, depth=3, lr=2e-3, BS=4096, pat=20, maxep=150, wd=1e-6, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    m=Net(len(unds),h,depth); opt=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=wd)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,maxep)
    best,bad,state=1e9,0,None; n=len(xtr); ep=0
    for ep in range(maxep):
        m.train(); perm=torch.randperm(n)
        for i in range(0,n,BS):
            idx=perm[i:i+BS]
            loss=((m(xtr[idx],utr[idx])-ytr[idx])**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step(); m.eval()
        with torch.no_grad(): v=((m(xva,uva)-yva)**2).mean().sqrt().item()
        if v<best-1e-6: best,bad,state=v,0,{k:t.clone() for k,t in m.state_dict().items()}
        else:
            bad+=1
            if bad>=pat: break
    m.load_state_dict(state); m.eval()
    with torch.no_grad(): pv=m(xva,uva).numpy()
    return m,(mu,sd),pv,ep+1,best

cfgs=[dict(h=96,depth=3,lr=2e-3,pat=12,maxep=60),      # 当前
      dict(h=128,depth=3,lr=1e-3,pat=25,maxep=200),
      dict(h=128,depth=2,lr=2e-3,pat=25,maxep=200),
      dict(h=256,depth=3,lr=1e-3,pat=25,maxep=200,BS=8192)]
best=None
for c in cfgs:
    t0=time.time(); m,meta,pv,eps,v = run(**c)
    r=C.rmse(va.iv.values,pv)
    print("{:<60} rmse={:.5f} ep={:3d} {:.0f}s".format(str(c),r,eps,time.time()-t0), flush=True)
    if best is None or r<best[0]: best=(r,m,meta,pv,c)

r,m,meta,pv,cfg = best
print("\nBEST:", r, cfg, flush=True)
torch.save(m.state_dict(), C.MOD/"mlp_best.pt")
json.dump(dict(cfg={k:(v if not isinstance(v,np.generic) else float(v)) for k,v in cfg.items()},
               rmse=round(r,5), mu=meta[0].tolist(), sd=meta[1].tolist(), unds=unds),
          open(C.MOD/"mlp_best_meta.json","w"), indent=1)

# 公平子集：只取"行数>=20"的切片
g = va.groupby(["trade_date","underlying","expiry"])["iv"].transform("size")
mask = (g>=20).values
print("\nsubset rows:", int(mask.sum()), "of", len(va))
sub = va[mask]
pv_sub = pv[mask]
print("MLP  on subset: {:.5f}".format(C.rmse(sub.iv.values, pv_sub)))
svi = json.load(open(C.LOG/"svi.json"))
print("SVI  on slice-out:", svi["rmse_out"], "(n_rows in svi script:", svi["n_eval"], ")")
