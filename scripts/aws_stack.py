"""Assemble v16 LambdaMART scores with v19 (multi-task bi-encoder + per-review CE) -> stacked LambdaMART on dev."""
import sys, os, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import *
from ltr import cv_lambdamart, fit_lambdamart, recall_from_scores, zscore_rows
set_seed(42, use_torch=False)   # fixed seeds; LightGBM also uses seed=42 (src/ltr.py)

USE_V20 = os.environ.get('USE_V20') == '1'
OUT_NAME = 'ltr20_scores.npz' if USE_V20 else 'ltr19_scores.npz'
catalog, train, test, tax = load_all(); fit, dev = make_split(train)
all_ids = np.array([c['item_id'] for c in catalog]); id2 = {x: i for i, x in enumerate(all_ids)}
gold = np.array([id2[t['item_id']] for t in dev])
L = np.load(CACHE_DIR / 'ltr2_scores.npz'); V = dict(np.load(CACHE_DIR / 'v19_scores.npz'))
W = np.load(CACHE_DIR / 'v20_scores.npz') if USE_V20 else None
if USE_V20: print('adding the v20 cross-encoder scores as extra features')
assert list(V['dev_qids']) == [t['query_id'] for t in dev]
K = 150

def build(I16, S16, I19, D19, C19, C20=None):
    n = len(I16); cand = np.zeros((n, K), np.int64); nf = 8 if C20 is not None else 6; F = np.full((n, K, nf), np.nan, np.float32)
    for q in range(n):
        u = list(dict.fromkeys(list(I16[q]) + list(I19[q])))[:K]
        if len(u) < K:
            used = set(u); extra = (x for x in range(len(all_ids)) if x not in used)
            u += [next(extra) for _ in range(K - len(u))]
        cand[q] = u
        p16 = {int(i): r for r, i in enumerate(I16[q][np.argsort(-S16[q])])}; s16 = dict(zip(I16[q].tolist(), S16[q].tolist()))
        p19 = {int(i): r for r, i in enumerate(I19[q])}; d19 = dict(zip(I19[q].tolist(), D19[q].tolist()))
        ce = dict(zip(I19[q][:C19.shape[1]].tolist(), C19[q].tolist()))
        ce_rank = {i: r for r, i in enumerate(sorted(ce, key=lambda x: -ce[x]))}
        if C20 is not None:
            ce2 = dict(zip(I19[q][:C20.shape[1]].tolist(), C20[q].tolist())); ce2_rank = {i: r for r, i in enumerate(sorted(ce2, key=lambda x: -ce2[x]))}
        for j, i in enumerate(u):
            i = int(i)
            row = [s16.get(i, np.nan), np.log1p(p16.get(i, 150)), d19.get(i, np.nan), np.log1p(p19.get(i, 150)),
                   ce.get(i, np.nan), np.log1p(ce_rank.get(i, 60))]
            if C20 is not None: row += [ce2.get(i, np.nan), np.log1p(ce2_rank.get(i, 40))]
            F[q, j] = row
    Z = np.stack([zscore_rows(np.nan_to_num(F[:, :, c], nan=np.nanmin(F[:, :, c]))) for c in ([0, 2, 4, 6] if C20 is not None else [0, 2, 4])], 2)
    return cand, np.concatenate([F, Z], 2)

cd, Xd = build(L['dev_idx'], L['dev_oof'], V['dev_idx'], V['dev_dense'].astype(np.float32), V['dev_ce'], W['dev_ce'] if USE_V20 else None)
ct, Xt = build(L['test_idx'], L['test_score'], V['test_idx'], V['test_dense'].astype(np.float32), V['test_ce'], W['test_ce'] if USE_V20 else None)
print("candidate recall@150 dev:", np.mean((cd == gold[:, None]).any(1)).round(4))
names = ['v16', 'v16_rank', 'v19_dense', 'v19_rank', 'ce', 'ce_rank', 'v16_z', 'v19_dense_z', 'ce_z']
# references
def r10(c, s): return recall_from_scores(c, s, gold)
print("v16 alone:", round(r10(cd, np.nan_to_num(Xd[:, :, 0], nan=-1e9)), 4),
      "| v19 dense alone:", round(r10(cd, np.nan_to_num(Xd[:, :, 2], nan=-1e9)), 4),
      "| CE alone:", round(r10(cd, np.nan_to_num(Xd[:, :, 4], nan=-1e9)), 4))
res = {}
sets = [('all', list(range(Xd.shape[2]))), ('v16+ce', [0, 1, 4, 5, 6, 8]), ('v16+dense', [0, 1, 2, 3, 6, 7])]
if USE_V20: sets += [('v16+ce+ce2', [0, 1, 4, 5, 6, 7, 10, 11, 13])]   # with ce2: cols 6,7 raw, z cols 8..11 = v16,dense,ce,ce2
for nm, fi in sets:
    oof, rounds = cv_lambdamart(Xd, cd, gold, feat_idx=fi, n_folds=5, rounds=1500)
    res[nm] = (r10(cd, oof), rounds, fi, oof); print(f"stack [{nm}] dev R@10 (5-fold CV) {res[nm][0]:.4f} rounds {rounds}")
v16_dev = np.nan_to_num(Xd[:, :, 0], nan=-1e9); v16_test = np.nan_to_num(Xt[:, :, 0], nan=-1e9)
res['v16 only'] = (r10(cd, v16_dev), 0, None, v16_dev)
best = max(res, key=lambda k: res[k][0]); _, rounds, fi, oof = res[best]; print("selected", best, round(res[best][0], 4))
if fi is None:
    ts = v16_test
else:
    m = fit_lambdamart(Xd, cd, gold, rounds=rounds, feat_idx=fi)
    ts = m.predict(Xt[:, :, fi].reshape(-1, len(fi))).reshape(ct.shape)
def top100(c, s):
    o = np.argsort(-s, 1)[:, :100]; return np.take_along_axis(c, o, 1), np.take_along_axis(s, o, 1).astype(np.float32)
di, ds = top100(cd, oof); ti, tsc = top100(ct, ts)
np.savez_compressed(CACHE_DIR / OUT_NAME, dev_idx=di, dev_oof=ds, test_idx=ti, test_score=tsc)
print('saved', OUT_NAME)
