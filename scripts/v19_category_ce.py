"""v19 — category-aware retrieval + per-review cross-encoder (needs a GPU: CUDA, or Apple MPS).

Data analysis showed that 79% of wrong top-1 predictions are in the SAME leaf category as the gold product,
so the category is already right; the hard part is telling look-alike products of one category apart.
So the category is used to train on exactly that:

  B1  multi-task bi-encoder (contriever-msmarco):
        InfoNCE over in-batch + hard negatives, where one hard negative per query is another training product of
        the SAME leaf category (ranked by zero-shot similarity) and one comes from BM25;
        + leaf-category classification heads on the query and product embeddings (weight 0.2 -> 0, decayed).
  A   category filter (my first idea): keep only products whose predicted leaf is in the query's top-10 leaves,
        rank them with the B1 bi-encoder (reported for comparison).
  B2  per-review cross-encoder (ms-marco-MiniLM-L-12): reads ONE review with the product text (no cutting of
        reviews), the product score is the mean over the 5 reviews; trained with a listwise softmax loss over
        groups of 16 (gold + 10 retrieval negatives + 5 same-leaf negatives).

Outputs cache/v19_scores.npz with B1 / BM25 / CE scores for the dev and test candidates (top-100 hybrid).
Each stage is skipped when its output exists. Usage (from the project root):
    python scripts/v19_category_ce.py >> logs/v19.log 2>&1
"""
import os, sys, math, time, json, random, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from data import load_all, make_split, clean_text, item_text, query_text, review_texts, CACHE_DIR, MODEL_DIR, SMOKE

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
from contextlib import nullcontext
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
HALF = torch.float16 if DEV == "cuda" else torch.float32          # fp16 matmul / autocast only on CUDA
def amp(): return torch.autocast("cuda", dtype=HALF) if DEV == "cuda" else nullcontext()
def empty_cache():
    if DEV == "cuda": torch.cuda.empty_cache()
    elif DEV == "mps": torch.mps.empty_cache()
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
    scaler = torch.cuda.amp.GradScaler(enabled=(DEV == "cuda")); step = 0; hist = []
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
            with amp():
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
    del model, opt; gc.collect(); empty_cache()

@torch.no_grad()
def encode(texts, max_len, bs=256):
    out = np.zeros((len(texts), 768), np.float16); order = np.argsort([-len(t) for t in texts])
    for s in range(0, len(texts), bs):
        ids = order[s:s + bs]
        b = tok(([texts[i] for i in ids]), padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEV)
        with amp():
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
    del enc; gc.collect(); empty_cache()
E = np.load(EMB); D = l2n(E["doc"]); Rtr = l2n(E["tr"]); Rte = l2n(E["te"])

def dense_top(R, k):
    Dt = torch.tensor(D, device=DEV, dtype=HALF); Q = l2n(R.mean(1)); I, S = [], []
    for s in range(0, len(Q), 2048):
        sc = (torch.tensor(Q[s:s + 2048], device=DEV, dtype=HALF) @ Dt.T).float()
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

# ------------------------------------------------------------------ B2: per-review cross-encoder, listwise
CE_DIR = MODEL_DIR / "v19_ce"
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
    ce = AutoModelForSequenceClassification.from_pretrained(CE_BASE).to(DEV).train()
    ce.gradient_checkpointing_enable()
    opt = torch.optim.AdamW(ce.parameters(), lr=CE["lr"], weight_decay=0.01)
    nsteps = (len(fit_rows) // CE["q_per_step"]) * CE["epochs"]; sch = get_linear_schedule_with_warmup(opt, int(0.05 * nsteps), nsteps)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEV == "cuda")); rng = random.Random(SEED + 1); step = 0; hist = []; t_ce = time.time()
    fit_pos = {r: j for j, r in enumerate(fit_rows)}
    for ep in range(CE["epochs"]):
        order = fit_rows.copy(); np.random.RandomState(100 + ep).shuffle(order)
        for s in range(0, len(order) - CE["q_per_step"] + 1, CE["q_per_step"]):
            groups, A, Bt = [], [], []
            for r in order[s:s + CE["q_per_step"]]:
                ret = [int(i) for i in Hfit[fit_pos[r]][:30] if i != gold[r]]
                sl = [i for i in same_leaf.get(r, []) if i not in ret]
                neg = rng.sample(ret, min(10, len(ret))) + sl[:5]
                neg += rng.sample([i for i in ret if i not in neg], max(0, CE["group"] - 1 - len(neg)))
                items = [int(gold[r])] + neg[:CE["group"] - 1]
                revs = [x for x in review_texts(train[r]) if x] or [""]
                a, b = pairs(revs, items); A += a; Bt += b; groups.append((len(items), len(revs)))
            enc_b = ce_batch(A, Bt)
            with amp():
                logit = ce(**enc_b).logits.squeeze(-1).float()
            loss, off = 0.0, 0
            for n_it, n_rv in groups:
                sc = logit[off:off + n_it * n_rv].view(n_it, n_rv).mean(1); off += n_it * n_rv
                loss = loss + F.cross_entropy(sc.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=DEV))
            loss = loss / len(groups)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(ce.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            hist.append(loss.item()); step += 1
            if step % 200 == 0: log(f"B2 ep{ep} step {step}/{nsteps} listwise loss {np.mean(hist[-200:]):.3f}")
            if (time.time() - t_ce) / 60 > CE["max_minutes"] or (SMOKE and step >= 20): break
        if (time.time() - t_ce) / 60 > CE["max_minutes"] or (SMOKE and step >= 20): break
    ce.save_pretrained(CE_DIR); ctok.save_pretrained(CE_DIR)
    log(f"B2 trained {step} steps: loss {np.mean(hist[:100]):.3f} -> {np.mean(hist[-100:]):.3f}")
    del ce, opt; gc.collect(); empty_cache()

@torch.no_grad()
def ce_score(insts, cand, topk):
    ce = AutoModelForSequenceClassification.from_pretrained(CE_DIR).to(DEV).eval()
    out = np.full((len(insts), topk), np.nan, np.float32)
    for q, t in enumerate(insts):
        revs = [x for x in review_texts(t) if x] or [""]
        a, b = pairs(revs, [int(i) for i in cand[q, :topk]])
        with amp():
            lg = ce(**ce_batch(a, b)).logits.squeeze(-1).float()
        out[q] = lg.view(topk, len(revs)).mean(1).cpu().numpy()
        if q % 2000 == 0: log(f"CE scoring {q}/{len(insts)}")
    return out

OUT = CACHE_DIR / "v19_scores.npz"
if not OUT.exists():
    dev_insts = [train[r] for r in dev_rows]
    ce_dev = ce_score(dev_insts, Hdev, CE["topk"])
    o = np.argsort(-ce_dev, 1); top = np.take_along_axis(Hdev[:, :CE["topk"]], o, 1)
    log(f"B2 CE alone on hybrid top-{CE['topk']}: dev R@10 {recall(top, g_dev, 10):.4f} (v11 CE: 0.6625)")
    ce_te = ce_score(test, Hte, CE["topk"])
    def pair_cos(R, I):
        Q = l2n(R.mean(1)); return np.einsum("nd,nkd->nk", Q, D[I])
    np.savez_compressed(OUT, alpha=ALPHA, dev_qids=np.array([t["query_id"] for t in dev_insts]),
                        dev_idx=Hdev.astype(np.int32), dev_dense=pair_cos(Rtr[dev_rows], Hdev).astype(np.float16), dev_ce=ce_dev,
                        test_idx=Hte.astype(np.int32), test_dense=pair_cos(Rte, Hte).astype(np.float16), test_ce=ce_te)
    log("saved", OUT)
print("DONE", flush=True)
