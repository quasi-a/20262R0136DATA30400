"""
ltr.py  (added in v09)
Feature-based learning-to-rank (LambdaMART with LightGBM) that fuses all signals.

This module never imports torch: on macOS, PyTorch and LightGBM each bundle an OpenMP runtime, and loading
both in one process can crash the kernel when LightGBM starts training.
"""
import numpy as np
try:
    import lightgbm as lgb
except ImportError:  # lightgbm is only needed when a ranker is trained
    lgb = None
from sklearn.model_selection import GroupKFold

LGB_PARAMS = dict(objective="lambdarank", metric="ndcg", ndcg_eval_at=[10], lambdarank_truncation_level=20,
                  learning_rate=0.03, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=42,
                  deterministic=True, force_row_wise=True)


def zscore_rows(x):
    return (x - np.nanmean(x, 1, keepdims=True)) / (np.nanstd(x, 1, keepdims=True) + 1e-6)


def recall_from_scores(cand, scores, gold_idx, k=10):
    order = np.argsort(-scores, 1)
    top = np.take_along_axis(cand, order[:, :k], 1)
    return float(np.mean((top == gold_idx[:, None]).any(1)))


def cv_lambdamart(X, cand, gold_idx, feat_idx=None, n_folds=5, rounds=600, params=LGB_PARAMS):
    """X: [n, K, F]. Out-of-fold scores + mean best iteration. Queries without a positive are not trained on."""
    n, K, F = X.shape
    feat_idx = list(range(F)) if feat_idx is None else feat_idx
    y = (cand == gold_idx[:, None]).astype(int)
    oof = np.zeros((n, K)); best_iters = []
    for tr, va in GroupKFold(n_splits=n_folds).split(np.arange(n), groups=np.arange(n)):
        trp = tr[y[tr].any(1)]; vap = va[y[va].any(1)]
        dtr = lgb.Dataset(X[trp][:, :, feat_idx].reshape(-1, len(feat_idx)), y[trp].ravel(), group=[K] * len(trp))
        dva = lgb.Dataset(X[vap][:, :, feat_idx].reshape(-1, len(feat_idx)), y[vap].ravel(), group=[K] * len(vap))
        m = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        best_iters.append(m.best_iteration or rounds)
        oof[va] = m.predict(X[va][:, :, feat_idx].reshape(-1, len(feat_idx)), num_iteration=m.best_iteration).reshape(len(va), K)
    return oof, int(np.mean(best_iters))


def fit_lambdamart(X, cand, gold_idx, rounds, feat_idx=None, params=LGB_PARAMS):
    n, K, F = X.shape
    feat_idx = list(range(F)) if feat_idx is None else feat_idx
    y = (cand == gold_idx[:, None]).astype(int)
    keep = y.any(1)
    d = lgb.Dataset(X[keep][:, :, feat_idx].reshape(-1, len(feat_idx)), y[keep].ravel(), group=[K] * int(keep.sum()))
    return lgb.train(params, d, rounds)


def l2norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def level_agreement(Pq, Pi, cand_idx, leaf_to_group=None, chunk=500):
    """Same as category.level_agreement, numpy only. sum_g P(g|query) P(g|item) per candidate."""
    if leaf_to_group is not None:
        G = leaf_to_group.max() + 1
        M = np.zeros((len(leaf_to_group), G), np.float32); M[np.arange(len(leaf_to_group)), leaf_to_group] = 1
        Pq, Pi = Pq @ M, Pi @ M
    out = np.zeros(cand_idx.shape, np.float32)
    for a in range(0, len(cand_idx), chunk):
        out[a:a + chunk] = np.einsum("ng,nkg->nk", Pq[a:a + chunk], Pi[cand_idx[a:a + chunk]])
    return out
