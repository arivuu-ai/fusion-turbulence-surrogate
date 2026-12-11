#!/usr/bin/env python
"""Train the flux-tube heat-flux surrogate.  Example: python train.py --split ood --name ood_full"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score, roc_auc_score

from fts import data
from fts.model import Surrogate

p = argparse.ArgumentParser()
p.add_argument("--split", choices=["id", "ood"], default="id")
p.add_argument("--name", default=None)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--bs", type=int, default=512)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--no-sym", action="store_true", help="drop the parity invariance")
p.add_argument("--head", choices=["profile", "scalar"], default="profile")
p.add_argument("--profile-weight", type=float, default=0.3)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
name = a.name or f"{a.split}_{a.head}{'_nosym' if a.no_sym else ''}_s{a.seed}"
torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"

d = data.load()
tr, va, te = data.splits(d, a.split, a.seed)
xt = data.transform(d["x"])
mean, std = data.fit_scaler(xt[tr])
gm, gs = d["grads"][tr].mean(0), d["grads"][tr].std(0)
T = lambda v: torch.as_tensor(v, device=dev)
X, G = T((xt - mean) / std), T((d["grads"] - gm) / gs)
Q, Qz = T(d["Q"]), T(d["Qz"])
unstable = Q > data.UNSTABLE_Q
lnQ = torch.log(Q.clamp(min=data.UNSTABLE_Q))
shape = Qz.clamp(min=0)
shape = shape / shape.sum(1, keepdim=True).clamp(min=1e-8)

model = Surrogate(symmetric=not a.no_sym, head=a.head).to(dev)
opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
steps = a.epochs * (len(tr) // a.bs)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)


def loss_fn(o, i):
    m = unstable[i]
    l = F.binary_cross_entropy_with_logits(o["logit"], m.float())
    l = l + F.huber_loss(o["lnQ"][m], lnQ[i][m])
    if a.head == "profile" and a.profile_weight:
        kl = F.kl_div(F.log_softmax(o["u"][m], -1), shape[i][m], reduction="batchmean")
        l = l + a.profile_weight * kl
    return l


@torch.no_grad()
def evaluate(idx):
    model.eval()
    outs = [model(X[j], G[j]) for j in torch.as_tensor(idx, device=dev).split(4096)]
    logit = torch.cat([o["logit"] for o in outs]).cpu().numpy()
    pred = torch.cat([o["lnQ"] for o in outs]).cpu().numpy()
    y, m = lnQ[idx].cpu().numpy(), unstable[idx].cpu().numpy()
    return dict(
        n=len(idx),
        acc=float(((logit > 0) == m).mean()),
        auroc=float(roc_auc_score(m, logit)),
        # fraction of truly unstable tubes the model would wrongly wave through as stable
        missed_unstable=float((logit[m] <= 0).mean()),
        r2_lnQ=float(r2_score(y[m], pred[m])),
        rmse_lnQ=float(np.sqrt(((y[m] - pred[m]) ** 2).mean())),
    )


tr_t = torch.as_tensor(tr, device=dev)
best, t0 = (1e9, None), time.time()
for ep in range(a.epochs):
    model.train()
    for i in tr_t[torch.randperm(len(tr_t), device=dev)].split(a.bs)[: len(tr) // a.bs]:
        opt.zero_grad(set_to_none=True)
        loss_fn(model(X[i], G[i]), i).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    v = evaluate(va)
    score = v["rmse_lnQ"] - v["auroc"]
    if score < best[0]:
        best = (score, {k: t.clone() for k, t in model.state_dict().items()})
    print(f"ep {ep:3d}  val acc {v['acc']:.4f} auroc {v['auroc']:.4f} r2 {v['r2_lnQ']:.4f}  {time.time()-t0:.0f}s", flush=True)

model.load_state_dict(best[1])
res = dict(args=vars(a), params=sum(q.numel() for q in model.parameters()), val=evaluate(va), test=evaluate(te))
if a.split == "ood":  # per QUASR class
    for c in data.QUASR_CLASSES:
        res[f"test_class{c}"] = evaluate(te[d["eq_class"][te] == c])

# parity-consistency diagnostic: how much does the prediction move under the symmetry transform?
from fts.model import parity
model.eval()
with torch.no_grad():
    j = torch.as_tensor(te[:8192], device=dev)
    res["parity_gap_lnQ"] = float((model(X[j], G[j])["lnQ"] - model(parity(X[j]), G[j])["lnQ"]).abs().mean())
    xb, gb = X[j[:1]], G[j[:1]]
    for _ in range(20): model(xb, gb)
    (torch.cuda.synchronize() if dev == "cuda" else None); t = time.time()
    for _ in range(200): model(xb, gb)
    (torch.cuda.synchronize() if dev == "cuda" else None); res["latency_ms_single"] = (time.time() - t) / 200 * 1e3
    t = time.time(); model(X[j], G[j]); (torch.cuda.synchronize() if dev == "cuda" else None)
    res["latency_us_per_tube_batched"] = (time.time() - t) / len(j) * 1e6

out = Path("runs") / name
out.mkdir(parents=True, exist_ok=True)
torch.save(dict(model=best[1], mean=mean, std=std, gm=gm, gs=gs, args=vars(a)), out / "model.pt")
(out / "metrics.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
