#!/usr/bin/env python
"""Baselines on the same splits: gradient-boosted trees on (a/LT, a/Ln, paper's hand-built feature)."""
import json, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from fts import data

d = data.load()
bmag, gb, cv, gx2 = d["x"][:, 0], d["x"][:, 1], d["x"][:, 2], d["x"][:, 6]
f_reg = np.mean((np.heaviside(cv, 0.0) + 0.2) * gx2**1.5 / bmag, axis=1)
f_cls = np.mean((np.heaviside(gb, 0.0) + 0.4) * np.sqrt(gx2 / bmag), axis=1)
m = d["Q"] > data.UNSTABLE_Q
y = np.log(np.clip(d["Q"], data.UNSTABLE_Q, None))
res = {}
for mode in ["id", "ood"]:
    tr, va, te = data.splits(d, mode)
    tr = np.concatenate([tr, va])
    Xc, Xr = np.column_stack([d["grads"], f_cls]), np.column_stack([d["grads"], f_reg])
    clf = HistGradientBoostingClassifier(max_iter=500).fit(Xc[tr], m[tr])
    reg = HistGradientBoostingRegressor(max_iter=500).fit(Xr[tr][m[tr]], y[tr][m[tr]])
    s = clf.predict_proba(Xc[te])[:, 1]
    pr = reg.predict(Xr[te][m[te]])
    res[mode] = dict(n=len(te), acc=float(((s > 0.5) == m[te]).mean()), auroc=float(roc_auc_score(m[te], s)),
                     missed_unstable=float((s[m[te]] <= 0.5).mean()),
                     r2_lnQ=float(r2_score(y[te][m[te]], pr)),
                     rmse_lnQ=float(np.sqrt(((y[te][m[te]] - pr) ** 2).mean())))
print(json.dumps(res, indent=2))
open("runs/baseline_gbt.json", "w").write(json.dumps(res, indent=2))
