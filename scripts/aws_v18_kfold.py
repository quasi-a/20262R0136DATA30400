"""v18 — 5-fold dense retraining + LambdaMART on all 20,000 training queries (run on the AWS GPU notebook).

Why: v16's LambdaMART learned from only the 2,000 dev queries, because every model trained on the 18,000 fit
queries scores them too well. Here every training query gets features from a dense model that never saw it
(5-fold, out-of-fold), so the ranker can learn from all 20,000 queries (10x more).

Stages (each skipped when its output already exists, so the script can be restarted):
  1. BM25 top-200 for all train + test queries                       -> cache/v18_bm25.npz
  2. zero-shot Contriever embeddings (docs, reviews)                  -> cache/v18_zs_*.npy
  3. for fold f in 0..4: fine-tune contriever-msmarco on the other 4 folds (BM25 hard negatives),
     encode docs, held-out train reviews and test reviews            -> cache/v18_f{f}_*.npy
  4. candidates (BM25 top-100 + dense top-100) and features, LambdaMART 5-fold CV on 20k queries,
     test scores averaged over the 5 dense models                    -> cache/ltr18_scores.npz

Usage (from the project root):  python scripts/aws_v18_kfold.py >> logs/v18.log 2>&1
On SageMaker run it from a notebook cell (a kernel inside a notebook session), otherwise the idle autostop stops the instance.
Result: dev R@10 0.6575 (v16: 0.7165), so it is not part of the final pipeline. Log: logs/v18_aws.log
"""
import os, sys, json, time, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np

from data import load_all, make_split, clean_text, item_text, query_text, review_texts, CACHE_DIR, SMOKE
from data import set_seed
set_seed(42)   # Python, NumPy, PyTorch (CPU and CUDA)

N_FOLDS = 5
CFG = dict(epochs=3, batch_size=64, lr=2e-5, temperature=0.05, n_hard=1, min_reviews=3, q_len=128, d_len=256,
           grad_ckpt=True, max_steps=30 if SMOKE else None)
BASE = "facebook/contriever-msmarco"
K_BM, K_DN = 100, 100
t0 = time.time()
def log(*a):
    print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)

catalog, train, test, _ = load_all()
if SMOKE:
    train, test = train[:600], test[:200]
fit, dev = make_split(train)
dev_q = {t["query_id"] for t in dev}
all_ids = np.array([c["item_id"] for c in catalog]); id2idx = {x: i for i, x in enumerate(all_ids)}
gold = np.array([id2idx[t["item_id"]] for t in train])
is_dev = np.array([t["query_id"] in dev_q for t in train])
fold = np.random.RandomState(0).permutation(len(train)) % N_FOLDS
nT, nX, N = len(train), len(test), len(catalog)
log(f"train {nT} (dev {is_dev.sum()}), test {nX}, catalog {N}")

# ---------------------------------------------------------------- 1. BM25
p = CACHE_DIR / "v18_bm25.npz"
if not p.exists():
    from bm25 import SparseBM25
    bm = SparseBM25(k1=3.0, b=1.0).fit([item_text(c, title_weight=5, store_weight=2) for c in catalog])
    Itr, Str = bm.search([query_text(t) for t in train], k=200, verbose=False)
    Ite, Ste = bm.search([query_text(t) for t in test], k=200, verbose=False)
    np.savez(p, tr_idx=Itr, tr_score=Str, te_idx=Ite, te_score=Ste)
    log("BM25 done")
BM = dict(np.load(p))

# ---------------------------------------------------------------- 2-3. dense
def dense_doc_text(c):
    return ". ".join(x for x in [clean_text(c["title"]), clean_text(c["store"]),
                                 clean_text(c["features"]), clean_text(c["description"])] if x)
doc_texts = [dense_doc_text(c) for c in catalog]

def encode_all(model_dir, tag, train_rows):
    from dense import Encoder, empty_cache
    enc = Encoder(model_dir)
    np.save(CACHE_DIR / f"v18_{tag}_doc.npy", enc.encode(doc_texts, max_len=256, desc=f"{tag} docs").astype(np.float16))
    np.save(CACHE_DIR / f"v18_{tag}_trrev.npy", enc.encode_reviews([train[i] for i in train_rows], review_texts).astype(np.float16))
    np.save(CACHE_DIR / f"v18_{tag}_terev.npy", enc.encode_reviews(test, review_texts).astype(np.float16))
    del enc; gc.collect(); empty_cache()

if not (CACHE_DIR / "v18_zs_terev.npy").exists():
    encode_all(BASE, "zs", np.arange(nT)); log("zero-shot embeddings done")
if os.environ.get("V18_PREP_ONLY") == "1":          # final10 only needs the BM25 run and the zero-shot embeddings above
    log("V18_PREP_ONLY=1: stopping after the BM25 / zero-shot caches"); sys.exit(0)

for f in range(N_FOLDS):
    if (CACHE_DIR / f"v18_f{f}_terev.npy").exists():
        continue
    from dense_train import train_biencoder
    import torch
    tr_rows = np.where(fold != f)[0]
    ex = [{"reviews": review_texts(train[i]), "pos": int(gold[i]),
           "hard": [int(x) for x in BM["tr_idx"][i][:30] if x != gold[i]]} for i in tr_rows]
    out = ROOT / "models" / f"v18_fold{f}"
    if (out / "config.json").exists() and (out / "prefix.json").exists():
        log(f"fold {f}: model already trained, reusing {out}")
    else:
        hist = train_biencoder(BASE, ex, doc_texts, str(out), seed=42 + f, **CFG)
        log(f"fold {f}: trained on {len(ex)} queries, loss {np.mean(hist[:50]):.3f} -> {np.mean(hist[-50:]):.3f}")
    gc.collect(); torch.cuda.empty_cache()
    encode_all(str(out), f"f{f}", np.where(fold == f)[0])
    log(f"fold {f}: embeddings done")

# ---------------------------------------------------------------- 4. features + LambdaMART
def l2n(x):
    x = x.astype(np.float32); return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)

def topk_dense(Q, D, k):
    import torch
    dev_ = "cuda" if torch.cuda.is_available() else "cpu"
    Dt = torch.tensor(D, device=dev_, dtype=torch.float16 if dev_ == "cuda" else torch.float32)
    I, S = [], []
    for s in range(0, len(Q), 2048):
        sc = (torch.tensor(Q[s:s + 2048], device=dev_, dtype=Dt.dtype) @ Dt.T).float()
        v, i = sc.topk(k, 1); I.append(i.cpu().numpy()); S.append(v.cpu().numpy())
    return np.concatenate(I), np.concatenate(S)

def union_cands(bm200, dn, K):
    """BM25 top-100 + dense top-100, padded with BM25 ranks 101-200 (always >= K distinct items)."""
    out = np.zeros((len(bm200), K), np.int64)
    for i in range(len(bm200)):
        out[i] = list(dict.fromkeys(list(bm200[i][:K_BM]) + list(dn[i]) + list(bm200[i][K_BM:])))[:K]
    return out

def bm25_feats(I200, S200, cand):
    """BM25 score / rank / z for each candidate (outside top-200: score = min of top-200, rank = 201)."""
    n, K = cand.shape; sc = np.zeros((n, K), np.float32); rk = np.full((n, K), 201, np.float32)
    for i in range(n):
        pos = {int(x): r for r, x in enumerate(I200[i])}
        for j, c in enumerate(cand[i]):
            r = pos.get(int(c))
            if r is None: sc[i, j] = S200[i].min()
            else: sc[i, j] = S200[i, r]; rk[i, j] = r + 1
    return [sc, np.log(rk), (sc - S200.mean(1, keepdims=True)) / (S200.std(1, keepdims=True) + 1e-6)]

def dense_feats(R, D, cand):
    """R [n,5,d] review embeddings (normalised), D [N,d] (normalised) -> set cosine, its z-score, rank, per-review max/mean/min."""
    Q = l2n(R.mean(1)); n, K = cand.shape
    cos = np.einsum("nd,nkd->nk", Q, D[cand]); pr = np.zeros((n, K, 3), np.float32)
    for s in range(0, n, 500):
        x = np.einsum("nrd,nkd->nkr", R[s:s + 500], D[cand[s:s + 500]])
        pr[s:s + 500] = np.stack([x.max(2), x.mean(2), x.min(2)], 2)
    full_mu, full_sd = cos.mean(1, keepdims=True), cos.std(1, keepdims=True) + 1e-6
    rank = np.argsort(np.argsort(-cos, 1), 1).astype(np.float32)
    return [cos, (cos - full_mu) / full_sd, np.log1p(rank), pr[..., 0], pr[..., 1], pr[..., 2]]

out_p = CACHE_DIR / "ltr18_scores.npz"
if not out_p.exists():
    K = 150
    doc_len = np.log1p(np.array([len(t) for t in doc_texts], np.float32))
    # out-of-fold dense embeddings for every training query
    Rtr = np.zeros((nT, 5, 768), np.float32); Dfold = []
    for f in range(N_FOLDS):
        rows = np.where(fold == f)[0]
        Rtr[rows] = l2n(np.load(CACHE_DIR / f"v18_f{f}_trrev.npy")); Dfold.append(l2n(np.load(CACHE_DIR / f"v18_f{f}_doc.npy")))
    Qtr = l2n(Rtr.mean(1))
    Itr_d = np.zeros((nT, K_DN), np.int64)
    for f in range(N_FOLDS):
        rows = np.where(fold == f)[0]; Itr_d[rows] = topk_dense(Qtr[rows], Dfold[f], K_DN)[0]
    # test: average cosine over the 5 fold models for candidate generation
    Rte_f = [l2n(np.load(CACHE_DIR / f"v18_f{f}_terev.npy")) for f in range(N_FOLDS)]
    acc = None
    import torch
    for f in range(N_FOLDS):
        Q = l2n(Rte_f[f].mean(1)); Dt = torch.tensor(Dfold[f], device="cuda", dtype=torch.float16)
        part = []
        for s in range(0, nX, 2048):
            part.append((torch.tensor(Q[s:s + 2048], device="cuda", dtype=torch.float16) @ Dt.T).float().cpu())
        part = torch.cat(part); acc = part if acc is None else acc + part; del Dt
    Ite_d = acc.topk(K_DN, 1).indices.numpy(); del acc; gc.collect()
    cand_tr = union_cands(BM["tr_idx"], Itr_d, K); cand_te = union_cands(BM["te_idx"], Ite_d, K)
    log(f"candidates: train recall@{K} {np.mean((cand_tr == gold[:, None]).any(1)):.4f}")
    Rzs_tr, Rzs_te, Dzs = l2n(np.load(CACHE_DIR / "v18_zs_trrev.npy")), l2n(np.load(CACHE_DIR / "v18_zs_terev.npy")), l2n(np.load(CACHE_DIR / "v18_zs_doc.npy"))
    def zs_feats(R, cand):
        Q = l2n(R.mean(1)); c = np.einsum("nd,nkd->nk", Q, Dzs[cand]); return [c, (c - c.mean(1, keepdims=True)) / (c.std(1, keepdims=True) + 1e-6)]
    NAMES = ["bm25", "bm25_logrank", "bm25_z", "dn_cos", "dn_z", "dn_logrank", "dn_rmax", "dn_rmean", "dn_rmin", "zs_cos", "zs_z", "doc_len"]
    # training features (dense part out-of-fold)
    Fd = np.zeros((nT, K, 6), np.float32)
    for f in range(N_FOLDS):
        rows = np.where(fold == f)[0]; Fd[rows] = np.stack(dense_feats(Rtr[rows], Dfold[f], cand_tr[rows]), 2)
    Xtr = np.concatenate([np.stack(bm25_feats(BM["tr_idx"], BM["tr_score"], cand_tr), 2), Fd,
                          np.stack(zs_feats(Rzs_tr, cand_tr), 2), doc_len[cand_tr][..., None]], 2).astype(np.float32)
    del Fd, Rtr; gc.collect()
    log("train features", Xtr.shape)
    from ltr import cv_lambdamart, fit_lambdamart, recall_from_scores
    oof, best = cv_lambdamart(Xtr, cand_tr, gold, n_folds=5, rounds=60 if SMOKE else 2000)
    log(f"LTR OOF R@10: all train {recall_from_scores(cand_tr, oof, gold):.4f} | dev {recall_from_scores(cand_tr[is_dev], oof[is_dev], gold[is_dev]):.4f} (v16: 0.7165) | rounds {best}")
    model = fit_lambdamart(Xtr, cand_tr, gold, rounds=int(best))
    # test: features from each fold model, LTR scores averaged
    Bte = np.stack(bm25_feats(BM["te_idx"], BM["te_score"], cand_te), 2); Zte = np.stack(zs_feats(Rzs_te, cand_te), 2)
    te_score = np.zeros(cand_te.shape, np.float64)
    for f in range(N_FOLDS):
        Xte = np.concatenate([Bte, np.stack(dense_feats(Rte_f[f], Dfold[f], cand_te), 2), Zte, doc_len[cand_te][..., None]], 2).astype(np.float32)
        te_score += model.predict(Xte.reshape(-1, Xte.shape[2])).reshape(cand_te.shape) / N_FOLDS
    def top100(c, s):
        o = np.argsort(-s, 1)[:, :100]; return np.take_along_axis(c, o, 1), np.take_along_axis(s, o, 1).astype(np.float32)
    di, ds = top100(cand_tr[is_dev], oof[is_dev]); ti, ts = top100(cand_te, te_score); ai, as_ = top100(cand_tr, oof)
    dev_qids = np.array([t["query_id"] for t in train])[is_dev]
    np.savez_compressed(out_p, dev_idx=di, dev_oof=ds, test_idx=ti, test_score=ts, train_idx=ai, train_oof=as_,
                        dev_qids=dev_qids, feature_names=np.array(NAMES))
    log("saved", out_p)
print("DONE", flush=True)
