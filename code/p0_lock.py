# -*- coding: utf-8 -*-
"""冻结数据：算指纹、清洗、生成三分、写实验卡片。"""
import sys, json, hashlib
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import clean, split, TRAIN_END, VAL_START, VAL_END, TEST_START

ROOT = Path(__file__).resolve().parents[1]
PROC, LOG = ROOT/"data"/"processed", ROOT/"logs"
LOG.mkdir(parents=True, exist_ok=True)
lines = []
def say(s=""):
    lines.append(str(s)); print(s)

src = PROC/"panel_full.csv"
h = hashlib.sha256()
with open(src, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
digest = h.hexdigest()
say("source : " + src.name)
say("sha256 : " + digest)

df = pd.read_csv(src, encoding="utf-8-sig")
say("raw rows      : %,d".replace("%,d", format(len(df), ",")))
n0 = len(df)
df = clean(df)
say("after clean   : {}  ({:.1f}%)".format(format(len(df), ","), 100*len(df)/n0))

tr, va, te = split(df)
say("train <= {}        : {}   days={}".format(TRAIN_END, format(len(tr), ","), tr.trade_date.nunique()))
say("val   {}..{} : {}   days={}".format(VAL_START, VAL_END, format(len(va), ","), va.trade_date.nunique()))
say("test  >= {}       : {}   days={}".format(TEST_START, format(len(te), ","), te.trade_date.nunique()))
say("IV mean: train={:.4f}  val={:.4f}  test={:.4f}".format(tr.iv.mean(), va.iv.mean(), te.iv.mean()))
say("by underlying (train): " + str(tr.underlying.value_counts().to_dict()))

lock = dict(
    source=src.name, sha256=digest, clean_rows=int(len(df)),
    split=dict(train_end=TRAIN_END, val_start=VAL_START, val_end=VAL_END, test_start=TEST_START),
    counts=dict(train=int(len(tr)), val=int(len(va)), test=int(len(te))),
    days=dict(train=int(tr.trade_date.nunique()), val=int(va.trade_date.nunique()), test=int(te.trade_date.nunique())),
    iv_mean=dict(train=float(tr.iv.mean()), val=float(va.iv.mean()), test=float(te.iv.mean())),
)
(LOG/"split.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
(LOG/"p0_lock.log").write_text("\n".join(lines), encoding="utf-8")
say("")
say("written: logs/split.json")
