# -*- coding: utf-8 -*-
"""P9：五张图。"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

plt.rcParams.update({"figure.dpi":130,"font.size":9,"axes.grid":True,"grid.alpha":.25})
FIG = C.FIG

# ---------- 1. 学习曲线 ----------
h = pd.read_csv(C.LOG/"mlp_history.csv")
fig, ax = plt.subplots(figsize=(6,3.8))
ax.plot(h.index, np.sqrt(h.train), label="train")
ax.plot(h.index, np.sqrt(h.val), label="val")
ax.set_xlabel("epoch"); ax.set_ylabel("RMSE (vol pts)"); ax.set_title("MLP learning curve")
ax.legend(); fig.tight_layout(); fig.savefig(FIG/"fig1_learning_curve.png"); plt.close(fig)

# ---------- 2. 预测 vs 真实 ----------
p = pd.read_csv(C.PROC/"val_pred_mlp.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(5,5))
for u, g in p.groupby("underlying"):
    ax.scatter(g.iv, g.pred, s=2, alpha=.25, label=str(u))
lim=[0, min(1.1, p.iv.max())]
ax.plot(lim,lim,"r--",lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("market IV"); ax.set_ylabel("predicted IV")
r = np.sqrt(np.mean((p.iv-p.pred)**2))
ax.set_title(f"out-of-sample (val)  RMSE={r:.4f}")
ax.legend(markerscale=4, fontsize=7)
fig.tight_layout(); fig.savefig(FIG/"fig2_pred_vs_true.png"); plt.close(fig)

# ---------- 3. 残差按货币性 ----------
p["resid"] = p.pred - p.iv
p["kbin"] = pd.cut(p.k, bins=np.linspace(-0.5,0.5,21))
g = p.groupby("kbin", observed=True)["resid"].agg(["mean","std","count"]).reset_index()
g["mid"] = g.kbin.apply(lambda x: x.mid)
fig, ax = plt.subplots(figsize=(6.5,3.8))
ax.axhline(0, color="k", lw=.8)
ax.plot(g.mid, g["mean"], "o-", ms=3, lw=1, color="C0")
ax.fill_between(g.mid, g["mean"]-g["std"], g["mean"]+g["std"], alpha=.2, color="C0")
ax.set_xlabel("k = ln(K/S)"); ax.set_ylabel("residual (pred - market)")
ax.set_title("residual by moneyness  (mean +/- 1sd)")
fig.tight_layout(); fig.savefig(FIG/"fig3_residual_by_moneyness.png"); plt.close(fig)

# ---------- 4. 三维曲面 ----------
meta = json.load(open(C.MOD/"mlp_best_meta.json"))
mu=np.array(meta["mu"],float); sd=np.array(meta["sd"],float); unds=meta["unds"]
cfg=meta.get("cfg",dict(h=96,depth=3))
class Net(nn.Module):
    def __init__(self,n,h,depth,emb=4):
        super().__init__()
        self.emb=nn.Embedding(n,emb); L=[]; inp=3+emb
        for _ in range(depth): L+=[nn.Linear(inp,h),nn.SiLU()]; inp=h
        L+=[nn.Linear(inp,1)]; self.body=nn.Sequential(*L)
    def forward(self,x,u): return nn.functional.softplus(self.body(torch.cat([x,self.emb(u)],-1)).squeeze(-1))
m=Net(len(unds),cfg["h"],cfg["depth"]); m.load_state_dict(torch.load(C.MOD/"mlp_best.pt")); m.eval()

tr, va = C.load()
und = "510050"
_cnt = va[va.underlying==und].groupby("trade_date").size()
day = _cnt.idxmax()
sub = va[(va.trade_date==day) & (va.underlying==und)]
grid_k = np.linspace(float(sub.k.min()), float(sub.k.max()), 60)
grid_t = np.linspace(float(sub.tau.min()), float(sub.tau.max()), 40)
KK, TT = np.meshgrid(grid_k, grid_t)
lvl = float(sub.level.median()) if len(sub) else float(va.level.median())
Xg = np.stack([KK.ravel(), TT.ravel(), np.full(KK.size, lvl)],1)
xs = torch.tensor((Xg-mu)/sd, dtype=torch.float32)
us = torch.tensor(np.full(len(Xg), unds.index(und)), dtype=torch.long)
with torch.no_grad(): Z = m(xs,us).numpy().reshape(KK.shape)

fig = plt.figure(figsize=(12,4.4))
for i,(title,Zd) in enumerate([("market quotes",None),("model surface",Z)]):
    ax = fig.add_subplot(1,2,i+1, projection="3d")
    if Zd is None:
        if len(sub): ax.scatter(sub.k, sub.tau, sub.iv, c=sub.iv, cmap="viridis", s=14)
    else:
        ax.plot_surface(KK, TT, Zd, cmap="viridis", alpha=.85, linewidth=0)
    ax.set_xlabel("k"); ax.set_ylabel("tau"); ax.set_zlabel("IV"); ax.set_title(f"{und} {day} - {title}")
    ax.view_init(22,-60)
fig.tight_layout(); fig.savefig(FIG/"fig4_surface_3d.png"); plt.close(fig)

# ---------- 5. 三种 delta ----------
g5 = pd.read_csv(C.PROC/"greeks_val.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(1,2, figsize=(11,3.9))
ax[0].scatter(g5.k, g5.delta_sticky, s=2, alpha=.15, label="sticky (textbook)")
ax[0].scatter(g5.k, g5.delta_full, s=2, alpha=.15, label="full (with skew)")
ax[0].set_xlabel("k"); ax[0].set_ylabel("delta"); ax[0].legend(markerscale=4, fontsize=7)
ax[0].set_title("sticky vs full delta")
ax[1].hist(g5["skew"], bins=120, color="C2", alpha=.85)
ax[1].axvline(0, color="k", lw=.8)
ax[1].set_xlabel("skew term = vega * dsigma/dk * (-1/S)"); ax[1].set_ylabel("count")
ax[1].set_title(f"skew correction  mean={g5["skew"].mean():+.4f}")
fig.tight_layout(); fig.savefig(FIG/"fig5_delta_compare.png"); plt.close(fig)

print("figs written:", [x.name for x in sorted(FIG.glob("fig*.png"))])