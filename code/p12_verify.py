# -*- coding: utf-8 -*-
"""复核：(1) 同架构下 有/无 标的 embedding 的对比  (2) level 是否真的退化过"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
torch.set_num_threads(8)
L=[]
def say(s=""):
    L.append(str(s)); print(s)

# ---------- (2) level 独立性检查 ----------
tr, va = C.load()
df = pd.concat([tr, va])
say("== level 独立性检查 ==")
say("唯一 (日期,标的) 组数: {}".format(df.groupby(['trade_date','underlying']).ngroups))
say("只有一个到期日的组数: {}".format(int((df.groupby(['trade_date','underlying']).expiry.nunique()==1).sum())))
# 手工重算 level，抽样比对
g = df.groupby(["trade_date","underlying"])
cnt = g.expiry.nunique()
bad = 0; checked = 0
rng = np.random.default_rng(0)
for (d,u), grp in g:
    if checked >= 40: break
    checked += 1
    med = grp.groupby("expiry").iv.median()
    for e in med.index:
        others = med.drop(e)
        lv = float(others.median()) if len(others) else np.nan
        rows = grp[grp.expiry==e]
        if len(rows)==0 or np.isnan(lv): continue
        if np.abs(rows.level.values - lv).max() > 1e-9:
            bad += 1
say("抽样 {} 组，level 与手工重算不一致的次数: {}".format(checked, bad))
say("结论: level 不含本合约自身 IV" if bad==0 else "结论: 存在不一致，需要修")

# ---------- (1) 架构一致下的消融 ----------
unds = C.underlyings(tr); umap={u:i for i,u in enumerate(unds)}
Ftr=np.stack([tr.k,tr.tau,tr.level],1); Fva=np.stack([va.k,va.tau,va.level],1)
mu,sd=C.std_fit(Ftr)
xt=torch.tensor((Ftr-mu)/sd,dtype=torch.float32); ut=torch.tensor(tr.underlying.map(umap).values)
xv=torch.tensor((Fva-mu)/sd,dtype=torch.float32); uv=torch.tensor(va.underlying.map(umap).values)
yt=torch.tensor(tr.iv.values,dtype=torch.float32); yv=torch.tensor(va.iv.values,dtype=torch.float32)

class Net(nn.Module):
    def __init__(self,n,emb,h=96,depth=3):
        super().__init__()
        self.emb=nn.Embedding(n,emb); A=[]; inp=3+emb
        for _ in range(depth): A+=[nn.Linear(inp,h),nn.SiLU()]; inp=h
        A+=[nn.Linear(inp,1)]; self.body=nn.Sequential(*A)
    def forward(self,x,u): return nn.functional.softplus(self.body(torch.cat([x,self.emb(u)],-1)).squeeze(-1))

def run(emb, seed=0, maxep=80, pat=12, lr=2e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    n_emb = len(unds) if emb>0 else 1
    m=Net(n_emb, max(emb,1)); o=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=1e-6)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(o,maxep)
    best,bad,st=1e9,0,None; n=len(xt); BS=4096
    f=lambda u: u if emb>0 else torch.zeros_like(u)
    for ep in range(maxep):
        m.train(); perm=torch.randperm(n)
        for i in range(0,n,BS):
            idx=perm[i:i+BS]
            loss=((m(xt[idx],f(ut[idx]))-yt[idx])**2).mean()
            o.zero_grad(); loss.backward(); o.step()
        sch.step(); m.eval()
        with torch.no_grad(): v=((m(xv,f(uv))-yv)**2).mean().sqrt().item()
        if v<best-1e-6: best,bad,st=v,0,{k:t.clone() for k,t in m.state_dict().items()}
        else:
            bad+=1
            if bad>=pat: break
    m.load_state_dict(st); m.eval()
    with torch.no_grad(): p=m(xv,f(uv)).numpy().astype(np.float64)
    return p, ep+1

say("\n== 同架构消融（softplus + 3 层 96，只改 embedding）==")
out={}
for name, emb in [("with und-embedding", 4), ("no und-embedding", 0)]:
    ps, eps = run(emb)
    r = C.rmse(va.iv.values, ps)
    hi = va.iv.values>0.36
    out[name]=dict(rmse=round(r,5), epochs=int(eps), rmse_hi=C.rmse(va.iv.values[hi], ps[hi]))
    say("  {:<22} RMSE={:.5f}  高IV段={:.4f}  epochs={}".format(name, r, out[name]["rmse_hi"], eps))

json.dump(out, open(C.LOG/"ablation_emb.json","w"), indent=1)
(C.LOG/"p12_verify.log").write_text("\n".join(L), encoding="utf-8")
