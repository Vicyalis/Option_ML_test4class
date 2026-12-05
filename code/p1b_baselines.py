# -*- coding: utf-8 -*-
"""P1b：加入水平特征后的五个基线。"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, r2_score
import lightgbm as lgb

t0=time.time()
tr, va = C.load()
unds = C.underlyings(tr)
say_lines=[]
def say(s=""):
    say_lines.append(str(s)); print(s)

say("loaded {:.1f}s  train={:,}  val={:,}  unds={}".format(time.time()-t0, len(tr), len(va), unds))
ytr = tr.iv.values.astype(np.float64); yva = va.iv.values.astype(np.float64)

Ftr = np.stack([tr.k, tr.tau, tr.level], 1)
Fva = np.stack([va.k, va.tau, va.level], 1)
mu, sd = C.std_fit(Ftr)
Xl_tr = np.hstack([(Ftr-mu)/sd, C.X(tr, unds, cols=("k",))[:,2:]])
Xl_va = np.hstack([(Fva-mu)/sd, C.X(va, unds, cols=("k",))[:,2:]])

pf = PolynomialFeatures(3, include_bias=False).fit(Ftr)
ps = StandardScaler().fit(pf.transform(Ftr))
Xp_tr = np.hstack([ps.transform(pf.transform(Ftr)), Xl_tr[:,3:]])
Xp_va = np.hstack([ps.transform(pf.transform(Fva)), Xl_va[:,3:]])
say("linear feats={}  poly feats={}".format(Xl_tr.shape[1], Xp_tr.shape[1]))

rows=[]
def rec(name, ptr, pva, secs, note="", yt=None):
    y0 = ytr if yt is None else yt
    r_tr = C.rmse(y0, ptr); r_va = C.rmse(yva, pva)
    rows.append(dict(model=name, rmse_train=round(r_tr,5), rmse_val=round(r_va,5),
                     mae_val=round(float(mean_absolute_error(yva,pva)),5),
                     r2_val=round(float(r2_score(yva,pva)),5), fit_s=round(secs,1), note=note))
    say("  {:<20} train={:.5f}  val={:.5f}  R2={:+.4f}  {:6.1f}s".format(name,r_tr,r_va,r2_score(yva,pva),secs))

say("\n== baselines (with level) ==")
t=time.time(); const=float(np.median(ytr))
rec("constant", np.full(len(ytr),const), np.full(len(yva),const), time.time()-t, "median={:.4f}".format(const))

t=time.time(); m=LinearRegression().fit(Xl_tr,ytr)
rec("linear", m.predict(Xl_tr), m.predict(Xl_va), time.time()-t)

t=time.time(); m=LinearRegression().fit(Xp_tr,ytr)
rec("poly3", m.predict(Xp_tr), m.predict(Xp_va), time.time()-t, "{} feat".format(Xp_tr.shape[1]))

N=15000; rng=np.random.default_rng(42)
idx=rng.choice(len(tr), size=min(N,len(tr)), replace=False)
t=time.time()
m=SVR(kernel="rbf", C=3.0, gamma="scale", epsilon=0.005, cache_size=600).fit(Xl_tr[idx],ytr[idx])
tf=time.time()-t
rec("svr_rbf(15k)", m.predict(Xl_tr[idx]), m.predict(Xl_va), tf, "n={:,}".format(len(idx)), yt=ytr[idx])

t=time.time()
m=lgb.LGBMRegressor(n_estimators=1200, learning_rate=0.05, num_leaves=63,
                    min_child_samples=50, subsample=0.8, colsample_bytree=0.9,
                    random_state=42, n_jobs=8, verbose=-1).fit(Xl_tr,ytr)
rec("lightgbm", m.predict(Xl_tr), m.predict(Xl_va), time.time()-t)

out=pd.DataFrame(rows).sort_values("rmse_val").reset_index(drop=True)
out.to_csv(C.LOG/"baseline_table_v2.csv", index=False, encoding="utf-8-sig")
(C.LOG/"p1b.log").write_text("\n".join(say_lines), encoding="utf-8")
say("\n== sorted ==")
say(out[["model","rmse_train","rmse_val","r2_val","fit_s"]].to_string(index=False))
