"""Pseudo labels for v20: the most confident test queries of the stacked v19 ranking (same share as the dev queries whose top-1 precision is >= 0.80), each product used once."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from data import *
from deconflict import calibrate_temperature

catalog, train, test, _ = load_all(); fit, dev = make_split(train)
all_ids = np.array([c["item_id"] for c in catalog]); id2 = {x: i for i, x in enumerate(all_ids)}
gold = np.array([id2[t["item_id"]] for t in dev])
R = np.load(CACHE_DIR / "ltr19_scores.npz")
T, _ = calibrate_temperature(R["dev_oof"], R["dev_idx"], gold)
def top1(S, I, T):
    L = S / T; L = L - L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)
    j = P.argmax(1); return I[np.arange(len(I)), j], P[np.arange(len(I)), j]
dt, dp = top1(R["dev_oof"], R["dev_idx"], T)
T_test = T * R["test_score"].std(1).mean() / R["dev_oof"].std(1).mean()
tt, tp = top1(R["test_score"], R["test_idx"], T_test)
order = np.argsort(-dp); correct = (dt == gold)[order]
prec = np.cumsum(correct) / np.arange(1, len(order) + 1)
ok = np.where(prec >= 0.80)[0]
thr = dp[order][ok.max()] if len(ok) else 1.01
frac = (dp >= thr).mean()
print(f"T={T:.3f}  dev: precision>=0.80 for the {frac:.1%} most confident queries (top-1 prob >= {thr:.3f})")
cand = np.argsort(-tp)[:int(round(frac * len(tp)))]          # same share of test, ranked by confidence (scale-free)
best = {}
for q in cand[np.argsort(-tp[cand])]:
    best.setdefault(int(tt[q]), int(q))                    # each product used once (most confident query wins)
rows = sorted(best.values()); items = [int(tt[q]) for q in rows]
json.dump({"rows": rows, "items": items, "threshold": float(thr)}, open(CACHE_DIR / "v20_pseudo.json", "w"))
print(f"pseudo-labelled test queries: {len(rows)} ({len(rows) / len(test):.1%})")
