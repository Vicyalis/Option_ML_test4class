# -*- coding: utf-8 -*-
"""公共模块：数据加载、水平特征、特征构造、指标。所有脚本统一从这里取。"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import clean, split

ROOT = Path(__file__).resolve().parents[1]
PROC, LOG, FIG, MOD = ROOT/"data"/"processed", ROOT/"logs", ROOT/"figs", ROOT/"models"
for p in (PROC, LOG, FIG, MOD): p.mkdir(parents=True, exist_ok=True)

_UNDS = None

def add_level(df):
    """每个合约的 level = 同一天、同标的、其他到期日的 IV 中位数（不含自己）。"""
    med = (df.groupby(["trade_date","underlying","expiry"]).iv.median()
             .rename("m").reset_index())
    pairs = med.merge(med, on=["trade_date","underlying"], suffixes=("","_o"))
    pairs = pairs[pairs.expiry != pairs.expiry_o]
    lvl = (pairs.groupby(["trade_date","underlying","expiry"]).m_o.median()
             .rename("level").reset_index())
    out = df.merge(lvl, on=["trade_date","underlying","expiry"], how="left")
    out["level"] = out["level"].fillna(out.groupby(["trade_date","underlying"]).iv.transform("median"))
    return out


def load(with_test=False):
    df = pd.read_csv(PROC/"panel_full.csv", encoding="utf-8-sig")
    df = clean(df)
    df["underlying"] = df["underlying"].astype(str)
    df = add_level(df)
    tr, va, te = split(df)
    return (tr, va, te) if with_test else (tr, va)


def underlyings(tr):
    return sorted(tr.underlying.unique())


def X(d, unds, cols=("k","tau","level")):
    parts = [d[list(cols)].values.astype(np.float64)]
    u = d.underlying.values
    parts.append(np.column_stack([(u == x).astype(np.float64) for x in unds]))
    return np.hstack(parts)


def std_fit(A):
    return A.mean(0), A.std(0) + 1e-12


def rmse(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.sqrt(np.mean((a-b)**2)))
