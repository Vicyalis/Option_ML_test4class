# -*- coding: utf-8 -*-
"""全局唯一的数据切分定义。所有脚本必须从这里取，不许自己写日期。"""

TRAIN_END  = "2023-12-31"
VAL_START  = "2024-01-01"
VAL_END    = "2024-12-31"
TEST_START = "2025-01-01"

CLEAN_RULES = dict(
    iv_min=0.02, iv_max=1.2,
    t_min=7/365, t_max=500/365,
    abs_k_max=0.6,
    keep_adj="M",
)


def clean(df):
    import numpy as np
    r = CLEAN_RULES
    d = df.copy()
    d = d[d["adj"] == r["keep_adj"]]
    d = d[d["iv"].between(r["iv_min"], r["iv_max"])]
    d = d[(d["T"] >= r["t_min"]) & (d["T"] <= r["t_max"])]
    d = d[d["k"].abs() <= r["abs_k_max"]]
    d = d[np.isfinite(d["iv"]) & np.isfinite(d["k"]) & np.isfinite(d["tau"])]
    return d.reset_index(drop=True)


def split(df):
    d = df["trade_date"].astype(str)
    tr = df[d <= TRAIN_END]
    va = df[(d >= VAL_START) & (d <= VAL_END)]
    te = df[d >= TEST_START]
    return (tr.reset_index(drop=True),
            va.reset_index(drop=True),
            te.reset_index(drop=True))
