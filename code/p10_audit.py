# -*- coding: utf-8 -*-
"""按 leakage-adversary / evaluation-reality-check 的检查项做机械自查。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

L=[]
def say(s=""):
    L.append(str(s)); print(s)

tr, va, te = C.load(with_test=True)
say("== 1. 形状 ==")
say("train {:,}  val {:,}  test {:,}".format(len(tr), len(va), len(te)))

say("\n== 2. 重复行（同合约同日）==")
for name, d in (("train",tr),("val",va),("test",te)):
    dup = d.duplicated(["contract_id","trade_date"]).sum()
    say("  {:<6} dup={}".format(name, dup))

say("\n== 3. 日期区间是否有交叠 ==")
for name,d in (("train",tr),("val",va),("test",te)):
    say("  {:<6} {} .. {}".format(name, d.trade_date.min(), d.trade_date.max()))
ov1 = len(set(tr.trade_date) & set(va.trade_date))
ov2 = len(set(va.trade_date) & set(te.trade_date))
say("  日期交叠: train∩val={}  val∩test={}".format(ov1, ov2))

say("\n== 4. 合约重叠（同一 contract_id 是否跨段出现）==")
a,b,c = set(tr.contract_id), set(va.contract_id), set(te.contract_id)
say("  train∩val={}  val∩test={}  train∩test={}".format(len(a&b), len(b&c), len(a&c)))
say("  说明：合约会在多个交易日重复出现，这是时序预测的正常情形；")
say("        模型不使用 contract_id 作为特征，因此不构成实体泄漏。")

say("\n== 5. level 特征是否含自身 IV ==")
one = tr.groupby(["trade_date","underlying"]).expiry.nunique()
single = (one==1).sum()
say("  训练集中只有 1 个到期日的 (日期,标的) 组数 = {}".format(int(single)))
say("  这些组里 level 会退化为该组全员中位数（含自身）→ 属于标签泄漏")
try:
    fallback = (tr.groupby(["trade_date","underlying"]).iv.transform("median") - tr.level).abs() < 1e-12
    say("  疑似退化行数: {:,}".format(int(fallback.sum())))
except Exception as e:
    say("  检查失败: {}".format(e))

say("\n== 6. 特征与标签的相关性 ==")
for c in ["k","tau","level"]:
    say("  corr({:>5}, iv) = {:+.4f}".format(c, np.corrcoef(tr[c], tr.iv)[0,1]))

say("\n== 7. 分布漂移 ==")
for c in ["k","tau","level","iv"]:
    say("  {:<6} train mean={:.4f} std={:.4f} | test mean={:.4f} std={:.4f}".format(
        c, tr[c].mean(), tr[c].std(), te[c].mean(), te[c].std()))

say("\n== 8. 切片误差（验证集，用 MLP 预测）==")
p = pd.read_csv(C.PROC/"val_pred_mlp.csv", encoding="utf-8-sig")
p["err"] = p.pred - p.iv
def rm(d): return float(np.sqrt(np.mean(d.err**2)))
say("  总体 RMSE = {:.5f}".format(rm(p)))
say("  按标的:")
for u,g in p.groupby("underlying"): say("    {:<8} n={:6d} RMSE={:.4f} bias={:+.4f}".format(u,len(g),rm(g),g.err.mean()))
p["kbin"]=pd.cut(p.k,[-1,-.3,-.15,-.05,.05,.15,.3,1])
say("  按货币性:")
for b,g in p.groupby("kbin",observed=True):
    if len(g)>50: say("    {:<14} n={:6d} RMSE={:.4f} bias={:+.4f}".format(str(b),len(g),rm(g),g.err.mean()))
p["tbin"]=pd.cut(p.tau,[0,.1,.2,.3,.5,.8,2])
say("  按期限:")
for b,g in p.groupby("tbin",observed=True):
    if len(g)>50: say("    {:<14} n={:6d} RMSE={:.4f} bias={:+.4f}".format(str(b),len(g),rm(g),g.err.mean()))
say("  按 IV 分位:")
p["vbin"]=pd.qcut(p.iv,5,duplicates="drop")
for b,g in p.groupby("vbin",observed=True):
    say("    {:<16} n={:6d} RMSE={:.4f} bias={:+.4f}".format(str(b)[:16],len(g),rm(g),g.err.mean()))

worst = max(((str(b), rm(g)) for b,g in p.groupby("kbin",observed=True) if len(g)>50), key=lambda x:x[1])
say("\n  最差切片: {} RMSE={:.4f}".format(*worst))

(C.LOG/"audit.txt").write_text("\n".join(L), encoding="utf-8")
