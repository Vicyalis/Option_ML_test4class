# -*- coding: utf-8 -*-
"""P2：MLP 曲面模型，3 个随机种子，早停 + 余弦退火。"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

torch.set_num_threads(8)
lines=[]
def say(s=""):
    lines.append(str(s)); print(s)

tr, va = C.load()
unds = C.underlyings(tr)
umap = {u:i for i,u in enumerate(unds)}
say("train={:,}  val={:,}  unds={}".format(len(tr), len(va), unds))

Ftr = np.stack([tr.k, tr.tau, tr.level],1).astype(np.float64)
Fva = np.stack([va.k, va.tau, va.level],1).astype(np.float64)
mu, sd = C.std_fit(Ftr)

def T(d, F):
    x = torch.tensor((F-mu)/sd, dtype=torch.float32)
    u = torch.tensor(d.underlying.map(umap).values, dtype=torch.long)
    y = torch.tensor(d.iv.values, dtype=torch.float32)
    return x, u, y

xtr, utr, ytr = T(tr, Ftr)
xva, uva, yva = T(va, Fva)

class Net(nn.Module):
    def __init__(self, n_und, h=96, emb=4):
        super().__init__()
        self.emb = nn.Embedding(n_und, emb)
        self.body = nn.Sequential(
            nn.Linear(3+emb, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, h//2), nn.SiLU(),
            nn.Linear(h//2, 1))
    def forward(self, x, u):
        return nn.functional.softplus(self.body(torch.cat([x, self.emb(u)], -1)).squeeze(-1))

BS = 4096
n = len(xtr)

def run(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = Net(len(unds)); opt = torch.optim.Adam(m.parameters(), lr=2e-3, weight_decay=1e-6)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 60)
    best, bad, state, hist = 1e9, 0, None, []
    for ep in range(60):
        m.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, BS):
            idx = perm[i:i+BS]
            p = m(xtr[idx], utr[idx])
            loss = ((p - ytr[idx])**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        sch.step()
        m.eval()
        with torch.no_grad():
            pv = m(xva, uva)
            v = ((pv - yva)**2).mean().sqrt().item()
        hist.append((tot/n, v))
        if v < best - 1e-6:
            best, bad = v, 0
            state = {k:t.clone() for k,t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= 12: break
    m.load_state_dict(state)
    return m, hist, ep+1

rows=[]; preds=[]
for seed in (0,1,2):
    t0=time.time()
    m, hist, eps = run(seed)
    m.eval()
    with torch.no_grad():
        pv = m(xva, uva).numpy()
    r = C.rmse(va.iv.values, pv)
    rows.append(dict(seed=seed, rmse_val=round(r,5), epochs=int(eps), secs=round(time.time()-t0,1)))
    preds.append(pv)
    say("seed {}: val RMSE={:.5f}  epochs={}  {:.0f}s".format(seed, r, eps, time.time()-t0))
    if seed == 0:
        torch.save(m.state_dict(), C.MOD/"mlp.pt")
        pd.DataFrame(hist, columns=["train","val"]).to_csv(C.LOG/"mlp_history.csv", index=False)
        json.dump(dict(mu=mu.tolist(), sd=sd.tolist(), unds=unds), open(C.MOD/"mlp_meta.json","w"))

P = np.mean(preds, axis=0)
rm = C.rmse(va.iv.values, P)
sg = float(np.std([x["rmse_val"] for x in rows]))
say("\n== MLP ==")
say("3 seeds: {:.5f} +/- {:.5f}".format(rm, sg))
say("ensemble: {:.5f}".format(rm if len(preds)==1 else C.rmse(va.iv.values, P)))
pd.DataFrame({"iv":va.iv.values, "pred":P, "k":va.k.values, "tau":va.tau.values,
              "level":va.level.values, "underlying":va.underlying.values,
              "expiry":va.expiry.values, "trade_date":va.trade_date.values}
             ).to_csv(C.PROC/"val_pred_mlp.csv", index=False, encoding="utf-8-sig")
json.dump(dict(seeds=rows, mean_rmse=round(rm,5), std_rmse=round(sg,5)), open(C.LOG/"mlp.json","w"), indent=1)
(C.LOG/"p2_mlp.log").write_text("\n".join(lines), encoding="utf-8")
say("written: logs/mlp.json")
