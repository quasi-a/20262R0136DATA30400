"""v22 — a second per-review listwise cross-encoder, trained from scratch with v19's hard negatives + pseudo labels,
scored on the top-100 of the stacked ranking, then stacked with everything (run on the AWS GPU notebook).

Why (from the v21 run): continuing the v19 cross-encoder with BM25 negatives made it worse (0.696 alone on the
stack's top-60; v19: 0.712 on the hybrid top-50), and its loss went up (1.10 -> 1.27). So the negatives matter:
v19's hybrid top-30 + same-leaf look-alikes are much harder than BM25's. v22 therefore
  * trains a NEW MiniLM-L12 cross-encoder with exactly v19's negatives (hybrid top-30 + 5 same-leaf products),
    a different seed, 2 epochs,
  * does NOT train on pseudo-labelled test queries any more: final11 (v21, which did) went up on dev (0.7405 ->
    0.7430) but down on Kaggle (0.779 -> 0.775). A model that saw some test queries during training scores them
    differently from dev queries, and the dev-trained stacker cannot see that. (The first v22 run with pseudo
    labels was stopped after 20 minutes and restarted without them.)
  * scores the top-100 of the v19 stack (so every candidate that reaches the final ranker has a CE score),
  * and stacks [v19 stack, v22 CE] with a LambdaMART (5-fold CV on dev); falls back to the v19 stack if it does
    not beat it on dev.
Output: models/v22_ce, cache/v22_scores.npz, cache/ltr22_scores.npz
Usage: python scripts/aws_v22_second_ce.py >> logs/v22.log 2>&1
"""
import os, sys, math, time, json, random, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from data import load_all, make_split, clean_text, item_text, query_text, review_texts, CACHE_DIR, MODEL_DIR, SMOKE

SEED = 7          # different seed from v19 (42) so the two cross-encoders make different mistakes
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEV = "cuda"
t0 = time.time()
def log(*a):
    print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)

BI_BASE = "facebook/contriever-msmarco"
CE_BASE = "cross-encoder/ms-marco-MiniLM-L-12-v2"
BI = dict(epochs=1 if SMOKE else 4, batch=48, lr=2e-5, head_lr=1e-3, tau=0.05, aux0=0.2, q_len=128, d_len=256)
CE = dict(epochs=1 if SMOKE else 2, q_per_step=2, group=16, lr=2e-5, r_len=160, max_len=384, topk=50,
          max_minutes=20 if SMOKE else 300)
K_CAND = 100

catalog, train, test, taxonomy = load_all()
if SMOKE:
    train, test = train[:800], test[:200]
fit, dev = make_split(train)
all_ids = np.array([c["item_id"] for c in catalog]); id2idx = {x: i for i, x in enumerate(all_ids)}; N = len(catalog)
path2leaf = {p: i for i, p in enumerate(taxonomy)}
def leaf_of(t):
    p = t["category_path"] if isinstance(t["category_path"], str) else " > ".join(t["category_path"])
    return path2leaf[p]
rows = {t["query_id"]: i for i, t in enumerate(train)}
fit_rows = np.array([rows[t["query_id"]] for t in fit]); dev_rows = np.array([rows[t["query_id"]] for t in dev])
gold = np.array([id2idx[t["item_id"]] for t in train]); leaf = np.array([leaf_of(t) for t in train])
item_leaf = np.full(N, -1); item_leaf[gold[fit_rows]] = leaf[fit_rows]          # only fit items: dev stays unseen
log(f"train {len(train)} (fit {len(fit_rows)}, dev {len(dev_rows)}), test {len(test)}")

def doc_text(c):
    return ". ".join(x for x in [clean_text(c["title"]), clean_text(c["store"]), clean_text(c["features"]),
                                 clean_text(c["description"])] if x)
DOCS = [doc_text(c) for c in catalog]
def l2n(x):
    x = x.astype(np.float32); return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)

# ------------------------------------------------------------------ inputs from v18 (BM25 + zero-shot Contriever)
BM = dict(np.load(CACHE_DIR / "v18_bm25.npz"))                                     # tr_idx/tr_score, te_idx/te_score
Dzs = l2n(np.load(CACHE_DIR / "v18_zs_doc.npy")); Qzs = l2n(np.load(CACHE_DIR / "v18_zs_trrev.npy").astype(np.float32).mean(1))
if SMOKE:
    BM["tr_idx"], BM["tr_score"] = BM["tr_idx"][:len(train)], BM["tr_score"][:len(train)]
    BM["te_idx"], BM["te_score"] = BM["te_idx"][:len(test)], BM["te_score"][:len(test)]
    Qzs = Qzs[:len(train)]

# same-leaf negatives: other FIT products of the gold's leaf, most similar to the query first (zero-shot)
by_leaf = {}
for r in fit_rows:
    by_leaf.setdefault(leaf[r], []).append(gold[r])
same_leaf = {}
for r in fit_rows:
    pool = np.array([i for i in by_leaf[leaf[r]] if i != gold[r]])
    if len(pool):
        same_leaf[r] = pool[np.argsort(-(Dzs[pool] @ Qzs[r]))][:20].tolist()
log("same-leaf negative pools ready, mean size", np.mean([len(v) for v in same_leaf.values()]).round(1))

# ------------------------------------------------------------------ B1: multi-task bi-encoder
class MTBi(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(BI_BASE); self.enc.gradient_checkpointing_enable()
        h = self.enc.config.hidden_size
        self.head_q = nn.Linear(h, 500); self.head_d = nn.Linear(h, 500)
    def embed(self, b):
        o = self.enc(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(o.dtype)
        return (o * m).sum(1) / m.sum(1).clamp(min=1e-9)

B1_DIR = MODEL_DIR / "v19_bi"
if not (B1_DIR / "config.json").exists():
    tok = AutoTokenizer.from_pretrained(BI_BASE); model = MTBi().to(DEV).train()
    rng = random.Random(SEED)
    params = [{"params": model.enc.parameters(), "lr": BI["lr"]},
              {"params": list(model.head_q.parameters()) + list(model.head_d.parameters()), "lr": BI["head_lr"]}]
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    steps_ep = len(fit_rows) // BI["batch"]; total = steps_ep * BI["epochs"] if not SMOKE else min(30, steps_ep * BI["epochs"])
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.cuda.amp.GradScaler(); step = 0; hist = []
    for ep in range(BI["epochs"]):
        order = fit_rows.copy(); np.random.RandomState(SEED + ep).shuffle(order)
        for s in range(0, len(order) - BI["batch"] + 1, BI["batch"]):
            rs = order[s:s + BI["batch"]]
            revs, seg = [], []
            for b, r in enumerate(rs):
                rv = [x for x in review_texts(train[r]) if x] or [""]
                for x in rng.sample(rv, rng.randint(min(3, len(rv)), len(rv))):
                    revs.append(x); seg.append(b)
            docs = [int(gold[r]) for r in rs]
            for r in rs:                                           # 1 same-leaf + 1 BM25 negative per query
                sl = same_leaf.get(r, []); bmn = [int(i) for i in BM["tr_idx"][r][:30] if i != gold[r]]
                docs.append(rng.choice(sl[:10]) if sl else rng.choice(bmn))
                docs.append(rng.choice(bmn))
            qb = tok(revs, padding=True, truncation=True, max_length=BI["q_len"], return_tensors="pt").to(DEV)
            db = tok([DOCS[i] for i in docs], padding=True, truncation=True, max_length=BI["d_len"], return_tensors="pt").to(DEV)
            seg_t = torch.tensor(seg, device=DEV); B = len(rs)
            with torch.autocast("cuda", dtype=torch.float16):
                re_ = model.embed(qb).float(); de = model.embed(db).float()
            qe = torch.zeros(B, re_.shape[1], device=DEV).index_add_(0, seg_t, re_) / torch.bincount(seg_t, minlength=B).unsqueeze(1)
            logits = F.normalize(qe, dim=-1) @ F.normalize(de, dim=-1).T / BI["tau"]
            did = torch.tensor(docs, device=DEV); gid = did[:B]
            same = did.unsqueeze(0) == gid.unsqueeze(1); same[torch.arange(B), torch.arange(B)] = False
            loss_rank = F.cross_entropy(logits.masked_fill(same, -1e4), torch.arange(B, device=DEV))
            yl = torch.tensor(leaf[rs], device=DEV)
            loss_aux = F.cross_entropy(model.head_q(qe), yl) + F.cross_entropy(model.head_d(de[:B]), yl)
            w = BI["aux0"] * max(0.0, 1 - step / total)
            loss = loss_rank + w * loss_aux
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            hist.append((loss_rank.item(), loss_aux.item())); step += 1
            if step % 100 == 0:
                h = np.array(hist[-100:]); log(f"B1 ep{ep} step {step}/{total} rank {h[:, 0].mean():.3f} aux {h[:, 1].mean():.3f}")
            if step >= total: break
        if step >= total: break
    model.enc.save_pretrained(B1_DIR); tok.save_pretrained(B1_DIR)
    torch.save({"head_q": model.head_q.state_dict(), "head_d": model.head_d.state_dict()}, B1_DIR / "heads.pt")
    h = np.array(hist); log(f"B1 trained: rank loss {h[:50, 0].mean():.3f} -> {h[-50:, 0].mean():.3f}, aux {h[:50, 1].mean():.3f} -> {h[-50:, 1].mean():.3f}")
    del model, opt; gc.collect(); torch.cuda.empty_cache()

@torch.no_grad()
def encode(texts, max_len, bs=256):
    out = np.zeros((len(texts), 768), np.float16); order = np.argsort([-len(t) for t in texts])
    for s in range(0, len(texts), bs):
        ids = order[s:s + bs]
        b = tok(([texts[i] for i in ids]), padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            o = enc(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(o.dtype)
        out[ids] = ((o * m).sum(1) / m.sum(1).clamp(min=1e-9)).float().cpu().numpy()
    return out

EMB = CACHE_DIR / "v19_emb.npz"
if not EMB.exists():
    tok = AutoTokenizer.from_pretrained(B1_DIR); enc = AutoModel.from_pretrained(B1_DIR).to(DEV).eval()
    D = encode(DOCS, 256); log("B1 docs encoded")
    def rev(insts): return encode([r for t in insts for r in review_texts(t)], 128).reshape(len(insts), 5, -1)
    np.savez(EMB, doc=D, tr=rev(train), te=rev(test)); log("B1 reviews encoded")
    del enc; gc.collect(); torch.cuda.empty_cache()
E = np.load(EMB); D = l2n(E["doc"]); Rtr = l2n(E["tr"]); Rte = l2n(E["te"])

def dense_top(R, k):
    Dt = torch.tensor(D, device=DEV, dtype=torch.float16); Q = l2n(R.mean(1)); I, S = [], []
    for s in range(0, len(Q), 2048):
        sc = (torch.tensor(Q[s:s + 2048], device=DEV, dtype=torch.float16) @ Dt.T).float()
        v, i = sc.topk(k, 1); I.append(i.cpu().numpy()); S.append(v.cpu().numpy())
    return np.concatenate(I), np.concatenate(S)

def recall(I, g, k):
    return float(np.mean((I[:, :k] == g[:, None]).any(1)))

Itr_d, Str_d = dense_top(Rtr, 300); Ite_d, Ste_d = dense_top(Rte, 300)
g_dev = gold[dev_rows]
log(f"B1 dense dev: R@10 {recall(Itr_d[dev_rows], g_dev, 10):.4f} R@100 {recall(Itr_d[dev_rows], g_dev, 100):.4f} (v14 dense: 0.6685 / 0.940)")

def rrf(Ia, Ib, alpha, k=K_CAND):
    out = np.zeros((len(Ia), k), np.int64)
    for q in range(len(Ia)):
        s = {}
        for r, i in enumerate(Ia[q]): s[int(i)] = s.get(int(i), 0) + alpha / (r + 1)
        for r, i in enumerate(Ib[q]): s[int(i)] = s.get(int(i), 0) + (1 - alpha) / (r + 1)
        out[q] = sorted(s, key=lambda x: -s[x])[:k]
    return out
best = None
for a in [0.0, 0.1, 0.2, 0.3]:
    H = rrf(BM["tr_idx"][dev_rows], Itr_d[dev_rows], a)
    r10, r100 = recall(H, g_dev, 10), recall(H, g_dev, 100); log(f"hybrid alpha={a}: dev R@10 {r10:.4f} R@100 {r100:.4f}")
    if best is None or r100 + r10 > best[1]: best = (a, r100 + r10)
ALPHA = best[0]
Hdev = rrf(BM["tr_idx"][dev_rows], Itr_d[dev_rows], ALPHA); Hte = rrf(BM["te_idx"], Ite_d, ALPHA)
Hfit = rrf(BM["tr_idx"][fit_rows], Itr_d[fit_rows], ALPHA, k=50)

# ------------------------------------------------------------------ A: category filter (user's pipeline) for comparison
heads = torch.load(B1_DIR / "heads.pt", map_location="cpu")
Wq, bq = heads["head_q"]["weight"].numpy(), heads["head_q"]["bias"].numpy()
Wd, bd = heads["head_d"]["weight"].numpy(), heads["head_d"]["bias"].numpy()
def softmax(x): x = x - x.max(1, keepdims=True); e = np.exp(x); return e / e.sum(1, keepdims=True)
Pq_dev = softmax(E["tr"].astype(np.float32)[dev_rows].mean(1) @ Wq.T + bq)
Pd = softmax(E["doc"].astype(np.float32) @ Wd.T + bd); item_top1 = Pd.argmax(1)
log(f"category heads: dev query leaf acc {np.mean(Pq_dev.argmax(1) == leaf[dev_rows]):.3f}, dev product leaf acc {np.mean(item_top1[g_dev] == leaf[dev_rows]):.3f}")
for kk in [5, 10]:
    topl = np.argsort(-Pq_dev, 1)[:, :kk]; Qd = l2n(Rtr[dev_rows].mean(1)); hits10 = []; keep_r = []
    for q in range(len(dev_rows)):
        cand = np.where(np.isin(item_top1, topl[q]))[0]
        keep_r.append(g_dev[q] in set(cand))
        top = cand[np.argsort(-(D[cand] @ Qd[q]))[:10]]; hits10.append(g_dev[q] in set(top))
    log(f"A) filter by query top-{kk} leaves + B1 dense: filter recall {np.mean(keep_r):.4f}, dev R@10 {np.mean(hits10):.4f}")

# ------------------------------------------------------------------ v22: second per-review cross-encoder
CE.update(epochs=1 if SMOKE else 2, max_minutes=20 if SMOKE else 330, topk=100)
L = dict(np.load(CACHE_DIR / "ltr19_scores.npz"))
def order_k(I, S, k=100): return np.take_along_axis(I, np.argsort(-S, 1), 1)[:, :k], -np.sort(-S, 1)[:, :k]
D_idx, D_s = order_k(L["dev_idx"], L["dev_oof"]); T_idx, T_s = order_k(L["test_idx"], L["test_score"])
P = json.load(open(CACHE_DIR / "v20_pseudo.json")); p_rows, p_items = np.array(P["rows"]), np.array(P["items"])
TEST = os.environ.get("V22_TEST") == "1"          # quick end-to-end check on 60 queries, separate output names
TAG = "v22_test" if TEST else "v22"
NQ = 60 if TEST else None
dev_e, test_e = dev[:NQ], test[:NQ]
D_idx, D_s, T_idx_full = D_idx[:NQ], D_s[:NQ], T_idx
T_s_e, T_idx_e = T_s[:NQ], T_idx[:NQ]
log(f"v22: fit {len(fit_rows)} + pseudo-labelled test {len(p_rows)}")
CE_DIR = MODEL_DIR / f"{TAG}_ce"
ctok = AutoTokenizer.from_pretrained(CE_BASE if not (CE_DIR / "config.json").exists() else CE_DIR)
def pairs(revs, items):
    a, b = [], []
    for i in items:
        for r in revs:
            a.append(r); b.append(DOCS[i])
    return a, b
def ce_batch(a, b):
    a = [" ".join(x.split()[:CE["r_len"]]) for x in a]
    return ctok(a, b, padding=True, truncation="longest_first", max_length=CE["max_len"], return_tensors="pt").to(DEV)

if not (CE_DIR / "config.json").exists():
    ce = AutoModelForSequenceClassification.from_pretrained(CE_BASE).to(DEV).train(); ce.gradient_checkpointing_enable()
    ex = [("f", int(r)) for r in fit_rows]   # no pseudo-labelled test queries: final11 showed they break the dev -> test link
    opt = torch.optim.AdamW(ce.parameters(), lr=CE["lr"], weight_decay=0.01)
    nsteps = (len(ex) // CE["q_per_step"]) * CE["epochs"]; sch = get_linear_schedule_with_warmup(opt, int(0.05 * nsteps), nsteps)
    scaler = torch.cuda.amp.GradScaler(); rng = random.Random(SEED + 1); step = 0; hist = []; t_ce = time.time()
    fit_pos = {r: j for j, r in enumerate(fit_rows)}
    stop = lambda: (time.time() - t_ce) / 60 > CE["max_minutes"] or ((SMOKE or TEST) and step >= 20)
    for ep in range(CE["epochs"]):
        order = list(ex); random.Random(200 + ep).shuffle(order)
        for s in range(0, len(order) - CE["q_per_step"] + 1, CE["q_per_step"]):
            groups, A, Bt = [], [], []
            for kind, r in order[s:s + CE["q_per_step"]]:
                if kind == "f":
                    g = int(gold[r]); ret = [int(i) for i in Hfit[fit_pos[r]][:30] if i != g]
                    sl = [i for i in same_leaf.get(r, []) if i not in ret]
                    neg = rng.sample(ret, min(10, len(ret))) + sl[:5]
                    revs = [x for x in review_texts(train[r]) if x] or [""]
                else:
                    g = int(p_items[r]); ret = [int(i) for i in T_idx_full[p_rows[r]][:30] if i != g]
                    neg = rng.sample(ret, min(15, len(ret)))
                    revs = [x for x in review_texts(test[p_rows[r]]) if x] or [""]
                neg += rng.sample([i for i in ret if i not in neg], max(0, min(CE["group"] - 1 - len(neg), len([i for i in ret if i not in neg]))))
                items = [g] + neg[:CE["group"] - 1]
                a, b = pairs(revs, items); A += a; Bt += b; groups.append((len(items), len(revs)))
            with torch.autocast("cuda", dtype=torch.float16):
                logit = ce(**ce_batch(A, Bt)).logits.squeeze(-1).float()
            loss, off = 0.0, 0
            for n_it, n_rv in groups:
                sc = logit[off:off + n_it * n_rv].view(n_it, n_rv).mean(1); off += n_it * n_rv
                loss = loss + F.cross_entropy(sc.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=DEV))
            loss = loss / len(groups)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ce.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            hist.append(loss.item()); step += 1
            if step % 1000 == 0: log(f"v22 ep{ep} step {step}/{nsteps} listwise loss {np.mean(hist[-1000:]):.3f}")
            if stop(): break
        if stop(): break
    ce.save_pretrained(CE_DIR); ctok.save_pretrained(CE_DIR)
    log(f"v22 CE trained {step} steps: loss {np.mean(hist[:200]):.3f} -> {np.mean(hist[-200:]):.3f}")
    del ce, opt; gc.collect(); torch.cuda.empty_cache()

@torch.no_grad()
def ce_score(insts, cand, topk):
    ce = AutoModelForSequenceClassification.from_pretrained(CE_DIR).to(DEV).eval()
    out = np.full((len(insts), topk), np.nan, np.float32)
    for q, t in enumerate(insts):
        revs = [x for x in review_texts(t) if x] or [""]
        a, b = pairs(revs, [int(i) for i in cand[q, :topk]])
        for s0 in range(0, len(a), 250):                       # 100 items x 5 reviews: two forward passes
            with torch.autocast("cuda", dtype=torch.float16):
                lg = ce(**ce_batch(a[s0:s0 + 250], b[s0:s0 + 250])).logits.squeeze(-1).float().cpu().numpy()
            if s0 == 0: allg = lg
            else: allg = np.concatenate([allg, lg])
        out[q] = allg.reshape(topk, len(revs)).mean(1)
        if q % 2000 == 0: log(f"v22 scoring {q}/{len(insts)}")
    return out

g_dev = gold[np.array([rows[t["query_id"]] for t in dev_e])]
OUT = CACHE_DIR / f"{TAG}_scores.npz"
if not OUT.exists():
    d = ce_score(dev_e, D_idx, CE["topk"])
    top = np.take_along_axis(D_idx, np.argsort(-d, 1), 1)
    log(f"v22 CE alone on stack top-100: dev R@10 {recall(top, g_dev, 10):.4f} (v19 CE 0.712 on hybrid top-50, v21 0.696)")
    te = ce_score(test_e, T_idx_e, CE["topk"])
    np.savez_compressed(OUT, dev_ce=d, test_ce=te); log("saved", OUT)

# ------------------------------------------------------------------ final stack: v19 stack + v21 CE + v22 CE
from ltr import cv_lambdamart, fit_lambdamart
W22 = np.load(OUT); W21 = None   # v21 CE was trained on pseudo-labelled test queries -> left out
z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
rk = lambda x: np.log1p(np.argsort(np.argsort(-x, 1), 1)).astype(np.float32)
def pad(C, k=100):
    Cf = np.full((len(C), k), np.nan, np.float32); Cf[:, :C.shape[1]] = C
    return np.where(np.isnan(Cf), np.nanmin(C, 1, keepdims=True) - 1.0, Cf)
def feats(S, C22, C21):
    cols = [S, rk(S), z(S), C22, rk(C22), z(C22)]
    if C21 is not None: C21 = pad(C21); cols += [C21, rk(C21), z(C21)]
    return np.stack(cols, 2).astype(np.float32)
r10 = lambda I, S: recall(np.take_along_axis(I, np.argsort(-S, 1), 1), g_dev, 10)
T_s = T_s_e
cands = {"v19 stack": (D_s, T_s)}
if False:   # ltr21 left out (pseudo labels)
    L21 = np.load(CACHE_DIR / "ltr21_scores.npz")
    if np.array_equal(L21["dev_idx"][:NQ], D_idx): cands["ltr21"] = (L21["dev_oof"][:NQ], L21["test_score"][:NQ])
for nm, (a, b) in cands.items(): log(f"dev R@10 {nm}: {r10(D_idx, a):.4f}")
for use21 in ([True, False] if W21 is not None else [False]):
    Xd = feats(D_s, W22["dev_ce"], W21["dev_ce"][:NQ] if use21 else None); Xt = feats(T_s, W22["test_ce"], W21["test_ce"][:NQ] if use21 else None)
    oof, rounds = cv_lambdamart(Xd, D_idx, g_dev)
    nm = "stack + v22" + (" + v21" if use21 else ""); log(f"dev R@10 {nm} (5-fold CV): {r10(D_idx, oof):.4f} rounds {rounds}")
    m = fit_lambdamart(Xd, D_idx, g_dev, rounds=max(rounds, 30))
    cands[nm] = (oof, m.predict(Xt.reshape(-1, Xt.shape[2])).reshape(len(T_s), D_idx.shape[1]))
best = max(cands, key=lambda k: r10(D_idx, cands[k][0]))
log(f"selected: {best} ({r10(D_idx, cands[best][0]):.4f})")
np.savez_compressed(CACHE_DIR / f"ltr{TAG[1:]}_scores.npz", dev_idx=D_idx, dev_oof=cands[best][0], test_idx=T_idx_e, test_score=cands[best][1])
print("DONE", flush=True)
