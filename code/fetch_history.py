# -*- coding: utf-8 -*-
"""全量抓取上交所期权风险指标：2015-02-09 至今。
并发 14 线程，按年分片存盘，可断点续传。预计 5-6 分钟。"""
import sys, time, json, ssl, urllib.request, urllib.parse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

ssl._create_default_https_context = ssl._create_unverified_context
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/"data"/"raw"/"risk"; RAW.mkdir(parents=True, exist_ok=True)
LOGS = ROOT/"logs"; LOGS.mkdir(parents=True, exist_ok=True)

SQL = "SSE_ZQPZ_YSP_GGQQZSXT_YSHQ_QQFXZB_DATE_L"
COLS = ["TRADE_DATE","SECURITY_ID","CONTRACT_ID","CONTRACT_TYPE",
        "DELTA_VALUE","GAMMA_VALUE","VEGA_VALUE","THETA_VALUE","RHO_VALUE","IMPLC_VOLATLTY"]
WORKERS = 14

def one(d, retry=3):
    q = urllib.parse.urlencode({"isPagination":"false","trade_date":d.replace("-",""),"sqlId":SQL,"contractSymbol":""})
    for k in range(retry):
        try:
            req = urllib.request.Request("http://query.sse.com.cn/commonQuery.do?"+q,
                headers={"User-Agent":UA, "Referer":"http://www.sse.com.cn/", "Accept":"*/*"})
            with urllib.request.urlopen(req, timeout=25) as r:
                js = json.loads(r.read().decode("utf-8","ignore"))
            return d, (js.get("result") or []), None
        except Exception as e:
            if k == retry-1: return d, [], type(e).__name__
            time.sleep(0.7*(k+1))

def trading_days():
    url=("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
         "CN_MarketData.getKLineData?symbol=sh510050&scale=240&ma=no&datalen=6000")
    req=urllib.request.Request(url, headers={"User-Agent":UA,"Referer":"https://finance.sina.com.cn/"})
    txt=urllib.request.urlopen(req, timeout=30).read().decode("utf-8","ignore")
    data=json.loads(txt[txt.find("["):txt.rfind("]")+1])
    return [x["day"] for x in data if x["day"] >= "2015-02-09"]

def main():
    days = trading_days()
    print(f"trading days: {len(days)}  {days[0]} .. {days[-1]}", flush=True)
    by_year = {}
    for d in days: by_year.setdefault(d[:4], []).append(d)

    t_all = time.time(); failed = []
    for y, ds in sorted(by_year.items()):
        out = RAW/f"risk_{y}.csv"
        if out.exists() and out.stat().st_size > 1000:
            print(f"{y}: skip (exists, {out.stat().st_size//1024} KB)", flush=True); continue
        t0 = time.time(); rows = []
        with ThreadPoolExecutor(WORKERS) as ex:
            futs = {ex.submit(one, d): d for d in ds}
            done = 0
            for f in as_completed(futs):
                d, res, err = f.result(); done += 1
                if err: failed.append(f"{d}\t{err}")
                for r in res:
                    r["trade_date"] = d; rows.append(r)
                if done % 60 == 0:
                    print(f"  {y} {done}/{len(ds)} rows={len(rows)} {time.time()-t0:.0f}s", flush=True)
        if rows:
            df = pd.DataFrame(rows)
            for c in COLS:
                if c not in df.columns: df[c] = None
            df[COLS].to_csv(out, index=False, encoding="utf-8-sig")
            print(f"{y}: saved {len(rows):>7,} rows / {len(ds)} days / {time.time()-t0:.0f}s", flush=True)
        else:
            print(f"{y}: NO DATA", flush=True)

    (LOGS/"fetch_failed.txt").write_text("\n".join(failed), encoding="utf-8")
    print(f"\nDONE in {(time.time()-t_all)/60:.1f} min, failed={len(failed)}", flush=True)

if __name__ == "__main__":
    main()