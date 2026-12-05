# -*- coding: utf-8 -*-
"""修正 poly3 对比：多项式只用原始 3 特征 (k, tau, level)。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

tr, va = C.load()
unds=C.underlyings(tr)
y_tr=tr.iv.values.astype(np.float64); y_va=va.iv.values.astype(np.float64)
Ftr=np.stack([tr.k,tr.tau,tr.level],1); Fva=np.stack([va.k,va.tau,va.level],1)
pf=PolynomialFeatures(3,include_bias=False).fit(Ftr); ps=StandardScaler().fit(pf.transform(Ftr))
oh=lambda g: np.column_stack([(g.underlying.values==u).astype(float) for u in unds])
mp=LinearRegression().fit(np.hstack([ps.transform(pf.transform(Ftr)),oh(tr)]), y_tr)
poly=mp.predict(np.hstack([ps.transform(pf.transform(Fva)),oh(va)]))
P=np.load(C.PROC/"val_pred_final.npy")
print("MLP(ratio+inter, wd1e-4, 3seeds) = {:.5f}".format(C.rmse(y_va,P)))
print("poly3(3 feats)                   = {:.5f}".format(C.rmse(y_va,poly)))
print("lightgbm(baseline)               = 0.07099")

rng=np.random.default_rng(42); n=len(y_va); d=[]
for _ in range(1000):
    i=rng.integers(0,n,n)
    d.append(C.rmse(y_va[i],P[i])-C.rmse(y_va[i],poly[i]))
d=np.array(d)
print("\nbootstrap 1000: diff={:+.5f}  95%CI=[{:+.5f},{:+.5f}]  P(MLP better)={:.3f}".format(
    d.mean(), np.percentile(d,2.5), np.percentile(d,97.5), (d<0).mean()))
hi=y_va>0.36
print("高IV段: MLP={:.5f}  poly3={:.5f}".format(C.rmse(y_va[hi],P[hi]), C.rmse(y_va[hi],poly[hi])))
print("\n相比最初 MLP 0.06973: 改善 {:.1f}%".format(100*(1-C.rmse(y_va,P)/0.06973)))
json.dump(dict(mlp=float(C.rmse(y_va,P)), poly3=float(C.rmse(y_va,poly)),
               diff=float(d.mean()), ci=[float(np.percentile(d,2.5)),float(np.percentile(d,97.5))],
               p=float((d<0).mean()), hi_mlp=float(C.rmse(y_va[hi],P[hi])),
               hi_poly=float(C.rmse(y_va[hi],poly[hi]))),
          open(C.LOG/"final_compare.json","w"), indent=1)
