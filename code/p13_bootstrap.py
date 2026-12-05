# -*- coding: utf-8 -*-
"""bootstrap 检验：优化后 MLP 与 poly3 的差异是否显著。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
torch.set_num_threads(8)

tr, va = C.load()
unds = C.underlyings(tr); umap={u:i for i,u in enumerate(unds)}
Ftr=np.stack([tr.k,tr.tau,tr.level],1); Fva=np.stack([va.k,va.tau,va.level],1)
mu,sd=C.std_fit(Ftr)
xt=torch.tensor((Ftr-mu)/sd,dtype=torch.float32); ut=torch.tensor(tr.underlying.map(umap).values)
xv=torch.tensor((Fva-mu)/sd,dtype=torch.float32)
yt=torch.tensor(tr.iv.values,dtype=torch.float32); yv=torch.tensor(va.iv.values,dtype=torch.float32)

class Net(nn.Module):
    def __init__(self,h=96,depth=3):
        super().__init__(); A=[]; inp=3
        for _ in range(depth): A+=[nn.Linear(inp,h),nn.SiLU()]; inp=h
        A+=[nn.Linear(inp,1)]; self.body=nn.Sequential(*A)
    def forward(self,x): return nn.functional.softplus(self.body(x).squeeze(-1))

def run_mlp(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m=Net(); o=torch.optim.Adam(m.parameters(),lr=2e-3,weight_decay=1e-6)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,80)
    best,bad,st=1e9,0,None; n=len(xt); BS=4096
    for ep in range(80):
        m.train(); perm=torch.randperm(n)
        for i in range(0,n,BS):
            idx=perm[i:i+BS]
            loss=((m(xt[idx])-yt[idx])**2).mean()
            o.zero_grad(); loss.backward(); o.step()
        sch.step(); m.eval()
        with torch.no_grad(): v=((m(xv)-yv)**2).mean().sqrt().item()
        if v<best-1e-6: best,bad,st=v,0,{k:t.clone() for k,t in m.state_dict().items()}
        else:
            bad+=1
            if bad>=12: break
    m.load_state_dict(st); m.eval()
    with torch.no_grad(): return m(xv).numpy().astype(np.float64), ep+1

mlp_preds=[]; eps=[]
for s in (0,1,2):
    p,e=run_mlp(s); mlp_preds.append(p); eps.append(e)
mlp = np.mean(mlp_preds,0)

pf=PolynomialFeatures(3,include_bias=False).fit(Ftr); ps=StandardScaler().fit(pf.transform(Ftr))
oh=lambda g: np.column_stack([(g.underlying.values==u).astype(float) for u in unds])
mp=LinearRegression().fit(np.hstack([ps.transform(pf.transform(Ftr)),oh(tr)]), tr.iv.values)
poly=mp.predict(np.hstack([ps.transform(pf.transform(Fva)),oh(va)]))

y=va.iv.values
print("MLP(no-emb, 3 seeds) RMSE = {:.5f}  epochs={}".format(C.rmse(y,mlp), eps))
print("poly3                RMSE = {:.5f}".format(C.rmse(y,poly)))

rng=np.random.default_rng(42); n=len(y); diffs=[]
for _ in range(1000):
    idx=rng.integers(0,n,n)
    d=C.rmse(y[idx],mlp[idx]) - C.rmse(y[idx],poly[idx])
    diffs.append(d)
diffs=np.array(diffs)
print("\nbootstrap 1000 次: RMSE 差 (MLP - poly3)")
print("  mean = {:+.5f}  95% CI = [{:+.5f}, {:+.5f}]".format(diffs.mean(), np.percentile(diffs,2.5), np.percentile(diffs,97.5)))
print("  P(MLP 更好) = {:.3f}".format(float((diffs<0).mean())))
json.dump(dict(mlp_rmse=float(C.rmse(y,mlp)), poly_rmse=float(C.rmse(y,poly)),
               diff_mean=float(diffs.mean()), ci=[float(np.percentile(diffs,2.5)), float(np.percentile(diffs,97.5))],
               p_better=float((diffs<0).mean()), epochs=eps),
          open(C.LOG/"bootstrap.json","w"), indent=1)
