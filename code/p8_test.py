# -*- coding: utf-8 -*-
"""P8：解封测试集，只跑这一次。所有模型在测试集上的最终数字。"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import r2_score
import lightgbm as lgb
torch.set_num_threads(8)

lines=[]
def say(s=""):
    lines.append(str(s)); print(s)

tr, va, te = C.load(with_test=True)
unds = C.underlyings(tr); umap={u:i for i,u in enumerate(unds)}
say("train={:,}  val={:,}  TEST={:,}  ({:.0f}% of all)".format(len(tr),len(va),len(te),100*len(te)/len(tr)))

def F(g):
    return np.stack([g.k.values, g.tau.values, g.level.values],1).astype(np.float64)
Ftr,Fva,Fte = F(tr),F(va),F(te)
ytr,yva,yte = tr.iv.values, va.iv.values, te.iv.values

rows=[]
def rec(name, pva, pte, secs):
    rows.append(dict(model=name,
                     rmse_val=round(C.rmse(yva,pva),5), rmse_test=round(C.rmse(yte,pte),5),
                     r2_test=round(float(r2_score(yte,pte)),5), fit_s=round(secs,1)))
    say("  {:<14} val={:.5f}  TEST={:.5f}  R2test={:+.4f}".format(name, C.rmse(yva,pva), C.rmse(yte,pte), r2_score(yte,pte)))

say("\n== 测试集最终结果 ==")
t=time.time(); c=float(np.median(ytr))
rec("constant", np.full(len(va),c), np.full(len(te),c), time.time()-t)

t=time.time()
pf=PolynomialFeatures(3,include_bias=False).fit(Ftr); ps=StandardScaler().fit(pf.transform(Ftr))
oh=lambda g: np.column_stack([(g.underlying.values==u).astype(float) for u in unds])
Xp_tr=np.hstack([ps.transform(pf.transform(Ftr)),oh(tr)])
Xp_va=np.hstack([ps.transform(pf.transform(Fva)),oh(va)])
Xp_te=np.hstack([ps.transform(pf.transform(Fte)),oh(te)])
m=LinearRegression().fit(Xp_tr,ytr)
rec("poly3", m.predict(Xp_va), m.predict(Xp_te), time.time()-t)

mu,sd = C.std_fit(Ftr)
sc=lambda A:(A-mu)/sd
Xl_tr=np.hstack([sc(Ftr),oh(tr)]); Xl_va=np.hstack([sc(Fva),oh(va)]); Xl_te=np.hstack([sc(Fte),oh(te)])
t=time.time()
m=lgb.LGBMRegressor(n_estimators=1200,learning_rate=0.05,num_leaves=63,min_child_samples=50,
                    subsample=0.8,colsample_bytree=0.9,random_state=42,n_jobs=8,verbose=-1).fit(Xl_tr,ytr)
rec("lightgbm", m.predict(Xl_va), m.predict(Xl_te), time.time()-t)

# --- MLP ---
cfg=dict(h=96,depth=3,lr=2e-3,BS=4096,pat=12,maxep=60)
class Net(nn.Module):
    def __init__(self,n,h,depth,emb=4):
        super().__init__()
        self.emb=nn.Embedding(n,emb); L=[]; inp=3+emb
        for _ in range(depth): L+=[nn.Linear(inp,h),nn.SiLU()]; inp=h
        L+=[nn.Linear(inp,1)]; self.body=nn.Sequential(*L)
    def forward(self,x,u): return nn.functional.softplus(self.body(torch.cat([x,self.emb(u)],-1)).squeeze(-1))

def prep(g):
    x=torch.tensor(sc(F(g)),dtype=torch.float32)
    u=torch.tensor(g.underlying.map(umap).values,dtype=torch.long)
    return x,u
xtr,utr=prep(tr); xva,uva=prep(va); xte,ute=prep(te)
ytr_t=torch.tensor(ytr,dtype=torch.float32); yva_t=torch.tensor(yva,dtype=torch.float32)

t=time.time(); torch.manual_seed(0); np.random.seed(0)
m=Net(len(unds),cfg["h"],cfg["depth"]); opt=torch.optim.Adam(m.parameters(),lr=cfg["lr"],weight_decay=1e-6)
sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg["maxep"])
best,bad,state=1e9,0,None; n=len(xtr)
for ep in range(cfg["maxep"]):
    m.train(); perm=torch.randperm(n)
    for i in range(0,n,cfg["BS"]):
        idx=perm[i:i+cfg["BS"]]
        loss=((m(xtr[idx],utr[idx])-ytr_t[idx])**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    sch.step(); m.eval()
    with torch.no_grad(): v=((m(xva,uva)-yva_t)**2).mean().sqrt().item()
    if v<best-1e-6: best,bad,state=v,0,{k_.clone() if hasattr(k_,'clone') else k_ for k_,v_ in []} or {k_:v_.clone() for k_,v_ in m.state_dict().items()}
    else:
        bad+=1
        if bad>=cfg["pat"]: break
m.load_state_dict(state); m.eval()
with torch.no_grad():
    pva=m(xva,uva).numpy(); pte=m(xte,ute).numpy()
rec("mlp", pva, pte, time.time()-t)

out=pd.DataFrame(rows).sort_values("rmse_test")
out.to_csv(C.LOG/"final_test.csv", index=False, encoding="utf-8-sig")
json.dump(dict(counts=dict(train=int(len(tr)),val=int(len(va)),test=int(len(te))),
               rows=rows, iv_mean=dict(train=float(np.mean(ytr)),val=float(np.mean(yva)),test=float(np.mean(yte)))),
          open(C.LOG/"final_test.json","w"), indent=1)
say("\n" + out.to_string(index=False))
say("\nTEST 只被使用这一次。")
(C.LOG/"p8_test.log").write_text("\n".join(lines), encoding="utf-8")
