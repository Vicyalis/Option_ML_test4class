# -*- coding: utf-8 -*-
"""P7：明日 IV 变动方向分类（方案 A）。标签来自下一个交易日，无法由当日特征推出。"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import lightgbm as lgb

lines=[]
def say(s=""):
    lines.append(str(s)); print(s)

t0=time.time()
df = pd.read_csv(C.PROC/"panel_full.csv", encoding="utf-8-sig",
                 usecols=["trade_date","contract_id","underlying","iv","k","tau","T","adj","delta","vega"])
df = df[(df.adj=="M") & df.iv.between(0.02,1.2) & (df["T"]>=7/365)]
df["underlying"]=df.underlying.astype(str)
df = df[np.isfinite(df.iv) & df.k.abs().le(0.6)].sort_values(["contract_id","trade_date"])

df["iv_next"] = df.groupby("contract_id")["iv"].shift(-1)
df["d_iv"] = df.iv_next - df.iv
df = df.dropna(subset=["d_iv"])
say("pairs: {:,}  ({:.1f}s)".format(len(df), time.time()-t0))

BAND = 0.005
df = df[df.d_iv.abs() > BAND]
df["y"] = (df.d_iv > 0).astype(int)
say("after band: {:,}   up-rate={:.3f}".format(len(df), df.y.mean()))

# 时间切分（与主实验一致，但不碰测试期）
d = df.trade_date.astype(str)
tr = df[d <= "2023-12-31"]; va = df[(d>="2024-01-01") & (d<="2024-12-31")]
say("train={:,}  val={:,}".format(len(tr), len(va)))

unds = sorted(tr.underlying.unique())
def F(g):
    num = np.stack([g.k, g.tau, g.iv, g.delta.abs(), g.vega],1).astype(np.float64)
    oh = np.column_stack([(g.underlying.values==u).astype(float) for u in unds])
    return np.hstack([num, oh])

Xtr, ytr = F(tr), tr.y.values
Xva, yva = F(va), va.y.values
sc = StandardScaler().fit(Xtr); Xtr_s=sc.transform(Xtr); Xva_s=sc.transform(Xva)

maj = max(yva.mean(), 1-yva.mean())
say("\nmajority baseline accuracy = {:.4f}".format(maj))

rows=[]
def rec(name, p, pr):
    rows.append(dict(model=name, acc=round(accuracy_score(yva,p),4),
                     f1=round(f1_score(yva,p),4), auc=round(roc_auc_score(yva,pr),4)))
    say("  {:<16} acc={:.4f}  f1={:.4f}  auc={:.4f}".format(
        name, accuracy_score(yva,p), f1_score(yva,p), roc_auc_score(yva,pr)))

lr=LogisticRegression(max_iter=2000, n_jobs=8).fit(Xtr_s,ytr)
rec("logistic", lr.predict(Xva_s), lr.predict_proba(Xva_s)[:,1])

gb=lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31,
                      min_child_samples=100, subsample=0.8, colsample_bytree=0.8,
                      random_state=42, n_jobs=8, verbose=-1).fit(Xtr,ytr)
rec("lightgbm", gb.predict(Xva), gb.predict_proba(Xva)[:,1])

say("\n混淆矩阵 (lightgbm):")
say(str(confusion_matrix(yva, gb.predict(Xva))))
say("\n重要特征 (lightgbm): " + str(dict(zip(["k","tau","iv","|delta|","vega"]+[u for u in unds],
                                         [round(float(x),1) for x in gb.feature_importances_]))))
pd.DataFrame(rows).to_csv(C.LOG/"clf_table.csv", index=False, encoding="utf-8-sig")
json.dump(dict(n=int(len(df)), up_rate=float(df.y.mean()), majority=float(maj), rows=rows),
          open(C.LOG/"clf.json","w"), indent=1)
(C.LOG/"p7_clf.log").write_text("\n".join(lines), encoding="utf-8")
