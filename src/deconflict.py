"""Test-set one-to-one deconfliction (v17).

Every test query is about a different product, so when many test queries put the same item near the top,
at most one of them can be right. We turn each query's scores into probabilities (softmax with a temperature
calibrated on dev), add up how much probability *other* test queries give each item, and penalise:

    score'(q, i) = log P(i | q) - g * log(1 + sum_{q' != q} P(i | q'))

Only claims from test queries are used (test products overlap train/dev products, so dev/train claims must not count).
"""
import numpy as np


def calibrate_temperature(scores, idx, gold, grid=None):
    """Temperature that minimises the dev negative log-likelihood of the gold item (queries whose gold is in the list)."""
    grid = np.geomspace(0.01, 10, 80) if grid is None else grid
    hit = idx == gold[:, None]; m = hit.any(1)
    best, best_nll = None, np.inf
    for T in grid:
        L = scores[m] / T; L = L - L.max(1, keepdims=True)
        lp = L - np.log(np.exp(L).sum(1, keepdims=True))
        nll = -lp[hit[m]].mean()
        if nll < best_nll:
            best, best_nll = float(T), nll
    return best, best_nll


def deconflict(scores, idx, T, g=2.0, n_items=None):
    """Return penalised scores (same shape as `scores`). `idx` holds catalog indices of the candidates."""
    n_items = int(idx.max()) + 1 if n_items is None else n_items
    L = scores / T
    E = np.exp(L - L.max(1, keepdims=True)); P = E / E.sum(1, keepdims=True)
    claims = np.zeros(n_items); np.add.at(claims, idx.ravel(), P.ravel())
    other = np.maximum(claims[idx] - P, 0.0)
    return np.log(P + 1e-12) - g * np.log1p(other)
