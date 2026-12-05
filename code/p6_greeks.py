# -*- coding: utf-8 -*-
"""P6：Greeks 三方对比。
  A. 我们的 BS（用官方 IV）  vs 交易所官方  -> 验证实现
  B. 我们的 BS（用模型 sigma） vs 官方      -> 模型误差传播
  C. 全微分 delta（含 skew 项）             -> 项目核心产出
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from bs import greeks as bs_greeks
from torch.func import grad, vmap

R, Q = 0.018, 0.0
lines=[]
def say(s=""):
    lines.append(str(s)); print(s)

tr, va = C.load()
unds = C.underlyings(tr); umap={u:i for i,u in enumerate(unds)}
meta = json.load(open(C.MOD/"mlp_best_meta.json"))
mu = np.array(meta["mu"], dtype=np.float32); sd = np.array(meta["sd"], dtype=np.float32)

class Net(nn.Module):
    def __init__(self, n, h, depth, emb=4):
        super().__init__()
        self.emb = nn.Embedding(n, emb)
        layers=[]; inp=3+emb
        for _ in range(depth):
            layers += [nn.Linear(inp,h), nn.SiLU()]; inp=h
        layers += [nn.Linear(inp,1)]
        self.body = nn.Sequential(*layers)
    def forward(self,x,u):
        return nn.functional.softplus(self.body(torch.cat([x,self.emb(u)],-1)).squeeze(-1))

cfg = meta.get("cfg", dict(h=128, depth=3))
m = Net(len(unds), cfg.get("h",128), cfg.get("depth",3))
m.load_state_dict(torch.load(C.MOD/"mlp_best.pt"))
m.eval()

S = va.spot.values.astype(np.float64)
K = va.strike.values.astype(np.float64)
T = va["T"].values.astype(np.float64)
cp = va.cp.values
iv_off = va.iv.values.astype(np.float64)

# --- 模型 sigma 与 dsigma/dk ---
kk = torch.tensor(va.k.values, dtype=torch.float32)
tt = torch.tensor(va.tau.values, dtype=torch.float32)
ll = torch.tensor(va.level.values, dtype=torch.float32)
uu = torch.tensor(va.underlying.map(umap).values, dtype=torch.long)
muT = torch.tensor(mu); sdT = torch.tensor(sd)

def f(k_, t_, l_, u_):
    x = torch.stack([(k_-muT[0])/sdT[0], (t_-muT[1])/sdT[1], (l_-muT[2])/sdT[2]])
    return m(x.unsqueeze(0), u_.unsqueeze(0)).squeeze(0)

with torch.no_grad():
    sig = vmap(f)(kk, tt, ll, uu).detach().numpy().astype(np.float64)
dsdk = vmap(grad(f, argnums=0))(kk, tt, ll, uu).detach().numpy().astype(np.float64)
say("model sigma: mean={:.4f}  dsigma/dk: mean={:+.4f}  p5={:+.4f} p95={:+.4f}".format(
    sig.mean(), dsdk.mean(), np.percentile(dsdk,5), np.percentile(dsdk,95)))

# --- 三套 Greeks ---
gA = bs_greeks(S, K, T, R, Q, iv_off, cp)     # 官方 IV 代入我们的 BS
gB = bs_greeks(S, K, T, R, Q, sig, cp)        # 模型 sigma 代入
skew = gB["vega"] * dsdk * (-1.0/S)
d_full = gB["delta"] + skew

def rep(name, a, b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    ok=np.isfinite(a)&np.isfinite(b); a,b=a[ok],b[ok]
    e=a-b
    say("  {:<26} n={:6d}  corr={:.4f}  RMSE={:.5f}  bias={:+.5f}  max={:.4f}".format(
        name, len(a), np.corrcoef(a,b)[0,1], np.sqrt(np.mean(e**2)), e.mean(), np.abs(e).max()))

say("\n== A. 实现验证（官方 IV 代入我们的 BS）==")
rep("delta", gA["delta"], va.delta.values)
rep("gamma", gA["gamma"], va.gamma.values)
rep("vega",  gA["vega"],  va.vega.values)
rep("theta", gA["theta"], va.theta.values)

say("\n== B. 模型 sigma 的粘性 Greeks vs 官方 ==")
rep("delta_sticky", gB["delta"], va.delta.values)
rep("gamma", gB["gamma"], va.gamma.values)
rep("vega", gB["vega"], va.vega.values)

say("\n== C. 全微分 delta vs 官方（官方是粘性口径，差异即 skew 项）==")
rep("delta_full", d_full, va.delta.values)
say("\nskew 项: mean={:+.5f} std={:.5f} p5={:+.5f} p95={:+.5f} |rel|={:.2f}%".format(
    skew.mean(), skew.std(), np.percentile(skew,5), np.percentile(skew,95),
    100*np.mean(np.abs(skew)/np.maximum(np.abs(gB["delta"]),1e-6))))

out = pd.DataFrame(dict(k=va.k.values, tau=va.tau.values, cp=cp, spot=S, strike=K,
                        iv_off=iv_off, sig=sig, dsdk=dsdk,
                        delta_off=va.delta.values, delta_sticky=gB["delta"], delta_full=d_full,
                        skew=skew, gamma_off=va.gamma.values, gamma_bs=gB["gamma"],
                        vega_off=va.vega.values, vega_bs=gB["vega"]))
out.to_csv(C.PROC/"greeks_val.csv", index=False, encoding="utf-8-sig")
json.dump(dict(n=int(len(out)), skew_mean=float(skew.mean()), skew_std=float(skew.std()),
               rel=float(np.mean(np.abs(skew)/np.maximum(np.abs(gB["delta"]),1e-6)))),
          open(C.LOG/"greeks.json","w"), indent=1)
(C.LOG/"p6_greeks.log").write_text("\n".join(lines), encoding="utf-8")