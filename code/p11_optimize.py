# -*- coding: utf-8 -*-
"""P11：针对审计发现的三个问题做优化 + 消融。
  问题1 高 IV 段系统性低估 -> 改对数目标
  问题2 科创50 两个标的误差大 -> 测试按标的缩放
  问题3 level 是否真的有用 -> 消融
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
torch.set_num_threads(8)

L=[]
def say(s=""):
    L.append(str(s)); print(s)

tr, va = C.load()
unds = C.underlyings(tr); umap={u:i for i,u in enumerate(unds)}
Ftr=np.stack([tr.k,tr.tau,tr.level],1); Fva=np.stack([va.k,va.tau,va.level],1)
mu,sd = C.std_fit(Ftr)
xtrx=torch.tensor((Ftr-mu)/sd,dtype=torch.float32); utr=torch.tensor(tr.underlying.map(umap).values)
xtva=torch.tensor((Fva-mu)/sd,dtype=torch.float32); uva=torch.tensor(va.underlying.map(umap).values)
iv_tr=tr.iv.values.astype(np.float64); iv_va=va.iv.values.astype(np.float64)
vega_tr=tr.vega.values.astype(np.float64)

class Net(nn.Module):
    def __init__(self,n,h=96,depth=3,emb=4):
        super().__init__()
        self.emb=nn.Embedding(n,emb); Ls=[]; inp=3+emb
        for _ in range(depth): Ls+=[nn.Linear(inp,h),nn.SiLU()]; inp=h
        Ls+=[nn.Linear(inp,1)]; self.body=nn.Sequential(*Ls)
    def forward(self,x,u): return self.body(torch.cat([x,self.emb(u)],-1)).squeeze(-1)

def run(target="linear", use_und=True, weight=None, seed=0, h=96, depth=3, lr=2e-3, pat=12, maxep=80):
    torch.manual_seed(seed); np.random.seed(seed)
    y = np.log(iv_tr) if target=="log" else iv_tr.copy()
    yt = torch.tensor(y, dtype=torch.float32)
    w = None
    if weight=="vega":
        w = torch.tensor(vega_tr/np.median(vega_tr), dtype=torch.float32)
    m = Net(len(unds), h, depth, 4 if use_und else 1)
    if not use_und:
        m.emb = nn.Embedding(1,1)
    opt=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=1e-6)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,maxep)
    best,bad,state=1e9,0,None; n=len(xtrx); BS=4096
    for ep in range(maxep):
        m.train(); perm=torch.randperm(n)
        for i in range(0,n,BS):
            idx=perm[i:i+BS]
            uu = utr[idx] if use_und else torch.zeros_like(utr[idx])
            p=m(xtrx[idx],uu)
            if w is None: loss=((p-yt[idx])**2).mean()
            else: loss=(((p-yt[idx])**2)*w[idx]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step(); m.eval()
        with torch.no_grad():
            pv=m(xtva, uva if use_und else torch.zeros_like(uva))
            pv_i = torch.exp(pv) if target=="log" else pv
            v=((pv_i-torch.tensor(iv_va,dtype=torch.float32))**2).mean().sqrt().item()
        if v<best-1e-6: best,bad,state=v,0,{k:t.clone() for k,t in m.state_dict().items()}
        else:
            bad+=1
            if bad>=pat: break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        pv=m(xtva, uva if use_und else torch.zeros_like(uva))
        pv_i = (torch.exp(pv) if target=="log" else pv).numpy().astype(np.float64)
    return pv_i, ep+1, best

def slices(pred, name):
    e = pred - iv_va
    hi = iv_va > 0.36
    ke = va.k.values
    r = dict(name=name, rmse=C.rmse(iv_va,pred), bias=float(e.mean()),
             rmse_hiIV=C.rmse(iv_va[hi],pred[hi]), bias_hiIV=float(e[hi].mean()),
             rmse_otm=C.rmse(iv_va[ke>0.15],pred[ke>0.15]))
    say("  {:<28} RMSE={:.5f} bias={:+.5f} | 高IV段={:.4f} (bias {}) | 虚值call={:.4f}".format(
        name, r["rmse"], r["bias"], r["rmse_hiIV"], "{:+.4f}".format(r["bias_hiIV"]), r["rmse_otm"]))
    return r

say("== 优化与消融（验证集）==")
res=[]
t=time.time(); p,ep,b = run("linear"); res.append(slices(p,"A. baseline (linear, und)"))
t=time.time(); p2,ep2,b2 = run("log"); res.append(slices(p2,"B. log-target"))
say("     (B 用了 {} 轮, {:.0f}s)".format(ep2, time.time()-t))
t=time.time(); p3,ep3,_ = run("log", weight="vega"); res.append(slices(p3,"C. log-target + vega 加权"))
t=time.time(); p4,_,_ = run("log", use_und=False); res.append(slices(p4,"D. 消融：去掉标的 embedding"))
sd_bak = sd.copy()
Ftr2=np.stack([tr.k,tr.tau],1); mu2=tr[["k","tau"]].mean().values; sd2=tr[["k","tau"]].std().values
xtrx_bak=xtrx.clone()
xtrx=torch.tensor((Ftr2-mu2)/sd2,dtype=torch.float32)
xtva2=torch.tensor((np.stack([va.k,va.tau],1)-mu2)/sd2,dtype=torch.float32)
xtva_bak=xtva.clone(); xtva=xtva2
class Net2(nn.Module):
    def __init__(self,n,h=96,depth=3,emb=4):
        super().__init__()
        self.emb=nn.Embedding(n,emb); Ls=[]; inp=2+emb
        for _ in range(depth): Ls+=[nn.Linear(inp,h),nn.SiLU()]; inp=h
        Ls+=[nn.Linear(inp,1)]; self.body=nn.Sequential(*Ls)
    def forward(self,x,u): return self.body(torch.cat([x,self.emb(u)],-1)).squeeze(-1)
# 手工跑一个无 level 版本
torch.manual_seed(0); np.random.seed(0)
m=Net2(len(unds)); o=torch.optim.Adam(m.parameters(),lr=2e-3)
yt=torch.tensor(np.log(iv_tr),dtype=torch.float32); best=1e9; bad=0; n=len(xtrx); BS=4096; st=None
for ep in range(80):
    m.train(); perm=torch.randperm(n)
    for i in range(0,n,BS):
        idx=perm[i:i+BS]
        loss=((m(xtrx[idx],utr[idx])-yt[idx])**2).mean()
        o.zero_grad(); loss.backward(); o.step()
    m.eval()
    with torch.no_grad():
        pv=torch.exp(m(xtva,uva))
        v=((pv-torch.tensor(iv_va,dtype=torch.float32))**2).mean().sqrt().item()
    if v<best-1e-6: best,bad,st=v,0,{k:t.clone() for k,t in m.state_dict().items()}
    else:
        bad+=1
        if bad>=12: break
m.load_state_dict(st); m.eval()
with torch.no_grad(): p5=torch.exp(m(xtva,uva)).numpy().astype(np.float64)
res.append(slices(p5,"E. 消融：去掉 level 特征"))

best_r = min(res, key=lambda x:x["rmse"])
say("\n最佳: {}  RMSE={:.5f}".format(best_r["name"], best_r["rmse"]))
say("对比 A->{}: {:.2f}% 改善".format(best_r["name"], 100*(1-best_r["rmse"]/res[0]["rmse"])))
json.dump(dict(rows=res, best=best_r), open(C.LOG/"optimize.json","w"), indent=1, ensure_ascii=False)
(C.LOG/"p11_opt.log").write_text("\n".join(L), encoding="utf-8")
