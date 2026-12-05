# -*- coding: utf-8 -*-
"""全量面板：2015-02-09 至今的官方 IV/Greeks + 标的价格 + 货币性 + 到期时间。"""
import sys, glob, time
from pathlib import Path
from datetime import date
import pandas as pd, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sse_data import fetch_etf_daily, parse_contract_id, fourth_wednesday

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/"data"/"raw"/"risk"
PROC = ROOT/"data"/"processed"; PROC.mkdir(parents=True, exist_ok=True)
ETF = {"510050":"sh510050","510300":"sh510300","510500":"sh510500","588000":"sh588000","588080":"sh588080"}
REN = {"TRADE_DATE":"trade_date","SECURITY_ID":"security_id","CONTRACT_ID":"contract_id",
       "CONTRACT_TYPE":"cp_cn","DELTA_VALUE":"delta","GAMMA_VALUE":"gamma","VEGA_VALUE":"vega",
       "THETA_VALUE":"theta","RHO_VALUE":"rho","IMPLC_VOLATLTY":"iv"}

t0=time.time()
d = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in sorted(glob.glob(str(RAW/"risk_*.csv")))],
              ignore_index=True).rename(columns=REN)
print("raw rows:", len(d), flush=True)

d["cp"] = d.cp_cn.map({"认购":"C","认沽":"P"})
meta = pd.DataFrame([parse_contract_id(c) for c in d.contract_id])
d = pd.concat([d.reset_index(drop=True), meta.reset_index(drop=True)], axis=1)
print("parsed, unmatched:", int(meta.isna().all(axis=1).sum()), flush=True)

d["expiry"] = d.yymm.map(lambda y: fourth_wednesday(2000+int(y[:2]), int(y[2:])))
d["trade_date"] = pd.to_datetime(d.TRADE_DATE if "TRADE_DATE" in d else d.trade_date).dt.date
d["T"] = [(e-t).days/365.0 for e,t in zip(d.expiry, d.trade_date)]
d["tau"] = np.sqrt(np.maximum(d["T"], 0))

spots=[]
for u,s in ETF.items():
    k = fetch_etf_daily(s, 6000); k["underlying"]=u; spots.append(k)
    print("etf", s, len(k), flush=True)
etf = pd.concat(spots, ignore_index=True)[["date","underlying","close"]].rename(
    columns={"date":"trade_date","close":"spot"})
d = d.merge(etf, on=["trade_date","underlying"], how="left")
d["k"] = np.log(d.strike/d.spot)
print("spot null:", int(d.spot.isna().sum()), flush=True)

keep = ["trade_date","contract_id","underlying","cp","strike","expiry","T","tau","spot","k",
        "iv","delta","gamma","vega","theta","adj","yymm"]
d = d[keep]
out = PROC/"panel_full.csv"
d.to_csv(out, index=False, encoding="utf-8-sig")
print(f"saved {len(d):,} rows -> {out}  ({out.stat().st_size/1e6:.1f} MB)  {time.time()-t0:.0f}s")
print(d.groupby(d.trade_date.astype(str).str[:4]).size().to_string())
