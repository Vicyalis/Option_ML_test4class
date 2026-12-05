# -*- coding: utf-8 -*-
"""上交所期权官方数据：风险指标（隐含波动率 + Greeks），2015-02-09 起按日可取。"""
import json, re, ssl, urllib.parse, urllib.request
from datetime import date, timedelta
import pandas as pd

ssl._create_default_https_context = ssl._create_unverified_context
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36"

RISK_SQL = "SSE_ZQPZ_YSP_GGQQZSXT_YSHQ_QQFXZB_DATE_L"


def _get_json(url, params, referer="http://www.sse.com.cn/"):
    full = url + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(full, headers={
        "User-Agent": UA, "Referer": referer, "Accept": "*/*",
        "Accept-Language": "zh-CN,zh;q=0.9",
    })
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def fetch_risk_indicators(d: str) -> pd.DataFrame:
    """d: 'YYYYMMDD'。返回当日全部期权合约的官方 IV 与 Greeks。"""
    j = _get_json("http://query.sse.com.cn/commonQuery.do",
                  {"isPagination": "false", "trade_date": d,
                   "sqlId": RISK_SQL, "contractSymbol": ""})
    rows = j.get("result") or []
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    keep = ["TRADE_DATE", "SECURITY_ID", "CONTRACT_ID", "CONTRACT_SYMBOL", "CONTRACT_TYPE",
            "DELTA_VALUE", "GAMMA_VALUE", "VEGA_VALUE", "THETA_VALUE", "RHO_VALUE", "IMPLC_VOLATLTY"]
    df = df[[c for c in keep if c in df.columns]].copy()
    for c in ["DELTA_VALUE", "GAMMA_VALUE", "VEGA_VALUE", "THETA_VALUE", "RHO_VALUE", "IMPLC_VOLATLTY"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.rename(columns={
        "TRADE_DATE": "trade_date", "SECURITY_ID": "security_id", "CONTRACT_ID": "contract_id",
        "CONTRACT_SYMBOL": "contract_symbol", "CONTRACT_TYPE": "cp_cn",
        "DELTA_VALUE": "delta", "GAMMA_VALUE": "gamma", "VEGA_VALUE": "vega",
        "THETA_VALUE": "theta", "RHO_VALUE": "rho", "IMPLC_VOLATLTY": "iv"})
    df["cp"] = df["cp_cn"].map({"认购": "C", "认沽": "P"})
    return df


CID = re.compile(r"^(?P<und>\d{6})(?P<cp>[CP])(?P<yymm>\d{4})(?P<adj>[AM])(?P<k>\d+)$")


def parse_contract_id(cid: str) -> dict:
    """510050C2612M02650 -> und=510050, cp=C, yymm=2612, adj=M, strike=2.650"""
    m = CID.match(str(cid))

    if not m:
        return {}
    k = int(m["k"])
    # 行权价编码：一般 4 位(×1000) 或 5 位(×1000) 视标的而定
    scale = 1000.0 if k >= 1000 else 100.0
    return {"underlying": m["und"], "cp_id": m["cp"], "yymm": m["yymm"],
            "adj": m["adj"], "strike": k / scale}


def fourth_wednesday(year: int, month: int) -> date:
    d = date(year, month, 1)
    wed = [d + timedelta(days=i) for i in range(31) if (d + timedelta(days=i)).month == month
           and (d + timedelta(days=i)).weekday() == 2]
    return wed[3]


def fetch_etf_daily(symbol: str = "sh510050", n: int = 2000) -> pd.DataFrame:
    """新浪 ETF 日线。"""
    url = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
           f"CN_MarketData.getKLineData?symbol={symbol}&scale=240&ma=no&datalen={n}")
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"})
    with urllib.request.urlopen(req, timeout=25) as r:
        txt = r.read().decode("utf-8", "ignore")
    data = json.loads(txt[txt.find("["): txt.rfind("]") + 1])
    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["day"]).dt.date
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["date", "open", "high", "low", "close", "volume"]]
