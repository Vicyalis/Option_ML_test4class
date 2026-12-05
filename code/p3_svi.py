# -*- coding: utf-8 -*-
"""P3：SVI 参数化曲面（Gatheral 2004）。每个 (日期,标的,到期日) 单独拟合 5 个参数。
用作"局部参数化模型"的对照：在切片内 70/30 分割，测插值能力。"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

lines=[]
def say(s=""):
    lines.append(str(s)); print(s)

tr, va = C.load()
say("val rows={:,}  days={}".format(len(va), va.trade_date.nunique()))

def svi_w(k, a, b, rho, m, sig):
    return a + b*(rho*(k-m) + np.sqrt((k-m)**2 + sig**2))

def fit(k, iv, T):
    w = iv**2 * T
    def res(p):
        a,b,rho,m,sig = p
        return svi_w(k,a,b,rho,m,sig) - w
    best=None
    for x0 in ([0.01,0.1,-0.5,0.0,0.1], [0.005,0.2,-0.7,-0.05,0.2]):
        try:
            r = least_squares(res, x0, bounds=([-1,1e-6,-0.999,-1.0,1e-4],[2,5,0.999,1.0,2.0]), max_nfev=200)
            if best is None or r.cost < best.cost: best=r
        except Exception:
            pass
    return best

rng = np.random.default_rng(0)
rows=[]
t0=time.time()
ngroup=0; ok=0
for (d,u,e), g in va.groupby(["trade_date","underlying","expiry"], sort=False):
    if len(g) < 20: continue
    ngroup += 1
    idx = rng.permutation(len(g))
    ntr = max(8, int(0.7*len(g)))
    tr_i, te_i = idx[:ntr], idx[ntr:]
    if len(te_i) < 3: continue
    k_tr = g.k.values[tr_i]; iv_tr = g.iv.values[tr_i]; T = float(g["T"].values[tr_i].mean())
    k_te = g.k.values[te_i]; iv_te = g.iv.values[te_i]
    r = fit(k_tr, iv_tr, T)
    if r is None or not r.success:
        continue
    p = r.x
    pred = np.sqrt(np.maximum(svi_w(k_te, *p), 1e-10)/T)
    rows.append(dict(n=len(te_i), err=float(np.sqrt(np.mean((pred-iv_te)**2))),
                     rmse_in=float(np.sqrt(np.mean((np.sqrt(np.maximum(svi_w(k_tr,*p),1e-10)/T)-iv_tr)**2)))))
    ok += 1

say("groups={}  fitted={}  {:.0f}s".format(ngroup, ok, time.time()-t0))
if rows:
    df = pd.DataFrame(rows)
    wr = float(np.sqrt(np.average(df.err**2, weights=df.n)))
    wr_in = float(np.sqrt(np.average(df.rmse_in**2, weights=df.n)))
    say("SVI 样本内 RMSE = {:.5f}".format(wr_in))
    say("SVI 切片外 RMSE = {:.5f}   (n={:,} 合约)".format(wr, int(df.n.sum())))
    json.dump(dict(groups=int(ngroup), fitted=int(ok), rmse_out=round(wr,5), rmse_in=round(wr_in,5),
                   n_eval=int(df.n.sum())), open(C.LOG/"svi.json","w"), indent=1)
    df.to_csv(C.LOG/"svi_slices.csv", index=False)
(C.LOG/"p3_svi.log").write_text("\n".join(lines), encoding="utf-8")
