try:
    display
except NameError:
    def display(x): print(x)
import sys, os
from pathlib import Path
# --- locate the repository (works in Jupyter, VS Code, Colab; any working directory) ---
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
def find_root():
    here = Path.cwd()
    for p in [here, *here.parents]:
        if (p / "src" / "data.py").exists():
            return p
    for f in here.glob("*/src/data.py"):
        return f.parent.parent
    raise FileNotFoundError("src/data.py not found - open the repository folder (20262R0136DATA30400) in VS Code / Jupyter.")
ROOT = find_root()
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT / "notebooks")

import random
import numpy as np
import pandas as pd
from data import *
from bm25 import SparseBM25, topk_rows

random.seed(42); np.random.seed(42); set_seed(42)
MAX_INSERT = 2           # at most 2 neighbour items inserted per query (replacing ranks 10 and 9)

catalog, train, test, taxonomy = load_all()
fit, dev = make_split(train)
all_ids = np.array([c["item_id"] for c in catalog])
id2idx = {x: i for i, x in enumerate(all_ids)}
dev_gold = np.array([id2idx[t["item_id"]] for t in dev])
cfg6 = json.load(open(CACHE_DIR / "v06_config.json"))

src = next(f for f in ["ltr3_scores.npz", "ltr2_scores.npz", "stack_scores.npz", "ltr_scores.npz"] if (CACHE_DIR / f).exists())   # v17 > v16 > v12 > v09
rk = dict(np.load(CACHE_DIR / src))
print("input ranking:", src)
dev_rank = np.take_along_axis(rk["dev_idx"], np.argsort(-rk["dev_oof"], 1), 1)
test_rank = np.take_along_axis(rk["test_idx"], np.argsort(-rk["test_score"], 1), 1)
base_dev = evaluate(all_ids[dev_rank], [t["item_id"] for t in dev], ks=(1, 9, 10, 100), name="input ranking (dev)")

# probability that slot k (1-based) holds the gold item, on dev
slot_value = np.array([(dev_rank[:, k - 1] == dev_gold).mean() for k in range(1, 11)])
print("P(gold at rank k), k=1..10:", np.round(slot_value, 4))

train_item = np.array([id2idx[t["item_id"]] for t in train])
row_of_qid = {t["query_id"]: i for i, t in enumerate(train)}
dev_self = np.array([row_of_qid[t["query_id"]] for t in dev])

# --- dense review-set embeddings (fine-tuned encoder from v06) ---
def cached_review_emb(name, insts):
    path = CACHE_DIR / f"ft2_{name}_rev_emb.npy"
    if path.exists() and len(np.load(path, mmap_mode="r")) == len(insts):
        return np.load(path).astype(np.float32)
    from dense import Encoder, empty_cache
    enc = Encoder(cfg6["model_dir"])
    E = enc.encode_reviews(insts, review_texts, max_len=128)
    np.save(path, E.astype(np.float16)); del enc; empty_cache()
    return E

def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)

R_dev = np.load(CACHE_DIR / "ft2_dev_rev_emb.npy").astype(np.float32)
R_test = np.load(CACHE_DIR / "ft2_test_rev_emb.npy").astype(np.float32)
R_fit = cached_review_emb("fit", fit)
row_fit = np.array([row_of_qid[t["query_id"]] for t in fit])
T = np.zeros((len(train), R_dev.shape[2]), np.float32)
T[row_fit] = l2n(R_fit.mean(1)); T[dev_self] = l2n(R_dev.mean(1))
Q_dev, Q_test = l2n(R_dev.mean(1)), l2n(R_test.mean(1))

def dense_nn(Q, self_rows=None, batch=1000):
    s1, s2, nb = [], [], []
    for a in range(0, len(Q), batch):
        S = Q[a:a + batch] @ T.T
        if self_rows is not None:
            S[np.arange(len(S)), self_rows[a:a + batch]] = -9
        idx, sc = topk_rows(S, 2)
        s1.append(sc[:, 0]); s2.append(sc[:, 1]); nb.append(idx[:, 0])
    s1, s2 = np.concatenate(s1), np.concatenate(s2)
    return s1 - s2, train_item[np.concatenate(nb)]                    # stat = cosine margin

# --- BM25 over review text ---
bm_rev = SparseBM25(k1=1.2, b=0.75).fit([query_text(t) for t in train])
def bm25_nn(insts, self_rows=None, batch=250):
    qs = [query_text(t) for t in insts]; st, nb = [], []
    for a in range(0, len(qs), batch):
        S = bm_rev.score(qs[a:a + batch])
        if self_rows is not None:
            S[np.arange(len(S)), self_rows[a:a + batch]] = -1
        idx, sc = topk_rows(S, 2)
        st.append(sc[:, 0] / np.maximum(sc[:, 1], 1e-6)); nb.append(idx[:, 0])
    return np.concatenate(st), train_item[np.concatenate(nb)]          # stat = score ratio

# Null queries: dense -> dev only (the encoder was trained on the fit queries, so their similarities are biased);
# BM25 -> dev + fit (no training involved; 10x more null samples = much tighter confidence bounds).
bm = dict(np.load(CACHE_DIR / "bm25_top200.npz"))
n_fit_bm = len(bm["fit_idx"])
null_bm = dev + fit[:n_fit_bm]
null_bm_self = np.array([row_of_qid[t["query_id"]] for t in null_bm])
neigh = {
    #          (null stat, null nn item, null candidates),             (test stat, test nn item, test candidates)
    "dense": (dense_nn(Q_dev, dev_self) + (rk["dev_idx"],),             dense_nn(Q_test) + (rk["test_idx"],)),
    "bm25":  (bm25_nn(null_bm, null_bm_self) + (np.concatenate([bm["dev_idx"], bm["fit_idx"]])[:, :100],),
              bm25_nn(test) + (bm["test_idx"][:, :100],)),
}

def wilson(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion k/n."""
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(c - h, 0.0), min(c + h, 1.0)

def local_fdr(stat_null, flag_null, stat_test, flag_test, qs=(0, .5, .8, .9, .95, .98, .99, .995, 1.0)):
    """p_match per bin, conservative: 1 - upper95(null rate) / lower95(test rate).
    A bin with only a handful of dev queries therefore cannot produce a confident p by chance."""
    edges = np.unique(np.quantile(stat_null, qs)); edges[0], edges[-1] = -np.inf, np.inf
    p = np.zeros(len(stat_test)); rows = []
    for flag in (True, False):
        for lo, hi in zip(edges[:-1], edges[1:]):
            a = (stat_null >= lo) & (stat_null < hi) & (flag_null == flag)
            b = (stat_test >= lo) & (stat_test < hi) & (flag_test == flag)
            rn, rt = a.mean(), b.mean()
            pm_point = float(np.clip(1 - rn / rt, 0, 1)) if rt > 0 else 0.0
            ub_null = wilson(a.sum(), len(stat_null))[1]; lb_test = wilson(b.sum(), len(stat_test))[0]
            pm = float(np.clip(1 - ub_null / lb_test, 0, 1)) if lb_test > 0 else 0.0
            p[b] = pm
            rows.append(dict(in_candidates=flag, bin=f"[{lo:.3f}, {hi:.3f})", n_null=int(a.sum()), n_test=int(b.sum()),
                             null_pct=100 * rn, test_pct=100 * rt, p_point=pm_point, p_match_conservative=pm))
    return p, pd.DataFrame(rows)

P, ITEM = {}, {}
for name, ((sn, nn_null, cand_null), (st, nn_test, cand_test)) in neigh.items():
    flag_dev = (cand_null == nn_null[:, None]).any(1)
    flag_test = (cand_test == nn_test[:, None]).any(1)
    P[name], table = local_fdr(sn, flag_dev, st, flag_test)
    ITEM[name] = nn_test
    est_true = (table.test_pct - table.null_pct).clip(lower=0).sum()
    print(f"\n=== {name} neighbours: estimated share of test queries with a detectable same-product neighbour ≈ {est_true:.1f}%")
    print(f"   conservative p_match > 0.05 for {100 * (P[name] > 0.05).mean():.1f}% of test queries")
    display(table.round(3))

final = test_rank[:, :100].copy()
n_changed, exp_gain = 0, 0.0
for q in range(len(test)):
    cands = {}
    for name in P:
        it, p = int(ITEM[name][q]), float(P[name][q])
        cands[it] = max(cands.get(it, 0.0), p)
    top = list(final[q, :10])
    slot = 10                                                  # next slot to give up (1-based)
    for it, p in sorted(cands.items(), key=lambda x: -x[1])[:MAX_INSERT]:
        if it in top or slot < 10 - MAX_INSERT + 1:
            continue
        if p > slot_value[slot - 1]:
            exp_gain += p - slot_value[slot - 1]
            top[slot - 1] = it; slot -= 1; n_changed += 1
    rest = [x for x in final[q] if x not in top]
    final[q, :10] = top; final[q, 10:] = rest[:90]
print(f"items inserted: {n_changed:,} ({n_changed / len(test):.1%} of test queries)")
print(f"expected Recall@10 gain on test (label-free estimate): {exp_gain / len(test):+.4f}")

write_submission(all_ids[final[:, :TOP_K]].tolist(), test, catalog, SUB_DIR / f"{STUDENT_ID}_v13_neighbor_transfer.csv")
write_submission(all_ids[final[:, :TOP_K]].tolist(), test, catalog, SUB_DIR / f"{STUDENT_ID}_final.csv")
with open(CACHE_DIR / "v13_config.json", "w") as f:
    json.dump({"input": src, "n_inserted": int(n_changed), "expected_gain": exp_gain / len(test)}, f, indent=1)
import shutil
_name = os.environ.get("FINAL_NAME")
if _name:
    shutil.copy(SUB_DIR / f"{STUDENT_ID}_final.csv", SUB_DIR / _name); print("copied to", SUB_DIR / _name)
