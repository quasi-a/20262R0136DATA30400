"""v21 — self-training round for the v19 per-review cross-encoder, scored on the stacked v19 candidates.

What I learned from final10: the v19 MiniLM cross-encoder alone reaches dev R@10 0.712 (better than the 41-feature
v16 LambdaMART, 0.7165, is only a little more) and the stack of both gets 0.7405. The v20 ELECTRA-base cross-encoder
was too slow: in 4 h it saw only 7.4k queries and got 0.66, so I stopped it. Two things were still missing:
  1. the v19 cross-encoder only scored the v19 hybrid top-50, so products that v16 found but v19 did not had no CE
     score in the stack. Here it scores the top-60 of the stacked ranking instead.
  2. the model never saw test reviews. 2,885 test queries whose stacked top-1 is very confident (dev precision >= 0.8
     at that confidence, each product once) get a pseudo label and the v19 model trains one more round on
     fit + these queries (lr 1e-5), like the self-training in P2c / v06.
Then a second LambdaMART stacks [v19 stack score, its rank, new CE score, its rank, z-scores] with 5-fold CV on dev;
if that is not better than the v19 stack, the v19 stack is kept.

Input:  models/v19_ce, cache/ltr19_scores.npz, cache/v20_pseudo.json, cache/v18_bm25.npz
Output: models/v21_ce, cache/v21_scores.npz, cache/ltr21_scores.npz
Usage:  python scripts/aws_v21_selftrain_ce.py >> logs/v21.log 2>&1
"""
import os, sys, time, json, random, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from data import load_all, make_split, clean_text, review_texts, CACHE_DIR, MODEL_DIR, SMOKE

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEV = "cuda"; t0 = time.time()
def log(*a): print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)
CE_BASE = str(MODEL_DIR / "v19_ce")
CE = dict(q_per_step=2, group=16, lr=1e-5, r_len=160, max_len=384, topk=60, max_minutes=10 if SMOKE else 100)
KC = 100   # candidates kept from the v19 stack

catalog, train, test, taxonomy = load_all()
fit, dev = make_split(train)
all_ids = np.array([c["item_id"] for c in catalog]); id2idx = {x: i for i, x in enumerate(all_ids)}
rows = {t["query_id"]: i for i, t in enumerate(train)}
fit_rows = np.array([rows[t["query_id"]] for t in fit]); gold = np.array([id2idx[t["item_id"]] for t in train])
def doc_text(c):
    return ". ".join(x for x in [clean_text(c["title"]), clean_text(c["store"]), clean_text(c["features"]), clean_text(c["description"])] if x)
DOCS = [doc_text(c) for c in catalog]
L = dict(np.load(CACHE_DIR / "ltr19_scores.npz"))
def order(I, S): return np.take_along_axis(I, np.argsort(-S, 1), 1)[:, :KC], -np.sort(-S, 1)[:, :KC]
D_idx, D_s = order(L["dev_idx"], L["dev_oof"]); T_idx, T_s = order(L["test_idx"], L["test_score"])
P = json.load(open(CACHE_DIR / "v20_pseudo.json"))
p_rows, p_items = np.array(P["rows"]), np.array(P["items"])
if SMOKE:
    p_rows, p_items, fit_rows = p_rows[:40], p_items[:40], fit_rows[:40]
log(f"pseudo-labelled test instances: {len(p_rows)}; fit instances: {len(fit_rows)}")
BM = dict(np.load(CACHE_DIR / "v18_bm25.npz"))

tok = AutoTokenizer.from_pretrained(CE_BASE)
def pairs(revs, items):
    a, b = [], []
    for i in items:
        for r in revs: a.append(" ".join(r.split()[:CE["r_len"]])); b.append(DOCS[i])
    return a, b
def batch(a, b):
    return tok(a, b, padding=True, truncation="longest_first", max_length=CE["max_len"], return_tensors="pt").to(DEV)

OUT_DIR = MODEL_DIR / "v21_ce"
if not (OUT_DIR / "config.json").exists():
    ce = AutoModelForSequenceClassification.from_pretrained(CE_BASE).to(DEV).train(); ce.gradient_checkpointing_enable()
    # one example = (reviews, gold item, negative pool)
    ex = []
    for r in fit_rows:
        ex.append((review_texts(train[r]), int(gold[r]), [int(i) for i in BM["tr_idx"][r][:40] if i != gold[r]]))
    for q, it in zip(p_rows, p_items):
        ex.append((review_texts(test[q]), int(it), [int(i) for i in T_idx[q][:30] if i != it]))
    rng = random.Random(SEED); rng.shuffle(ex)
    nsteps = len(ex) // CE["q_per_step"]
    opt = torch.optim.AdamW(ce.parameters(), lr=CE["lr"], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.05 * nsteps), nsteps); scaler = torch.cuda.amp.GradScaler()
    hist, t_ce = [], time.time()
    for s in range(0, len(ex) - CE["q_per_step"] + 1, CE["q_per_step"]):
        A, B, groups = [], [], []
        for revs, g, pool in ex[s:s + CE["q_per_step"]]:
            revs = [x for x in revs if x] or [""]
            items = [g] + rng.sample(pool, min(CE["group"] - 1, len(pool)))
            a, b = pairs(revs, items); A += a; B += b; groups.append((len(items), len(revs)))
        with torch.autocast("cuda", dtype=torch.float16):
            lg = ce(**batch(A, B)).logits.squeeze(-1).float()
        loss, off = 0.0, 0
        for n_it, n_rv in groups:
            sc = lg[off:off + n_it * n_rv].view(n_it, n_rv).mean(1); off += n_it * n_rv
            loss = loss + F.cross_entropy(sc.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=DEV))
        loss = loss / len(groups)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ce.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
        hist.append(loss.item())
        if len(hist) % 200 == 0: log(f"v21 step {len(hist)}/{nsteps} loss {np.mean(hist[-200:]):.3f}")
        if (time.time() - t_ce) / 60 > CE["max_minutes"]: break
    ce.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
    log(f"v21 CE trained {len(hist)} steps: loss {np.mean(hist[:100]):.3f} -> {np.mean(hist[-100:]):.3f}")
    del ce, opt; gc.collect(); torch.cuda.empty_cache()

@torch.no_grad()
def score(insts, cand):
    ce = AutoModelForSequenceClassification.from_pretrained(OUT_DIR).to(DEV).eval()
    out = np.full((len(insts), CE["topk"]), np.nan, np.float32)
    for q, t in enumerate(insts):
        revs = [x for x in review_texts(t) if x] or [""]
        a, b = pairs(revs, [int(i) for i in cand[q, :CE["topk"]]])
        with torch.autocast("cuda", dtype=torch.float16):
            out[q] = ce(**batch(a, b)).logits.squeeze(-1).float().view(CE["topk"], len(revs)).mean(1).cpu().numpy()
        if q % 2000 == 0: log(f"v21 scoring {q}/{len(insts)}")
    return out

OUT = CACHE_DIR / "v21_scores.npz"
g_dev = np.array([id2idx[t["item_id"]] for t in dev])
if not OUT.exists():
    d = score(dev if not SMOKE else dev[:50], D_idx)
    top = np.take_along_axis(D_idx[:len(d), :CE["topk"]], np.argsort(-d, 1), 1)
    log(f"v21 CE alone on stack top-{CE['topk']}: dev R@10 {np.mean((top[:, :10] == g_dev[:len(d), None]).any(1)):.4f}")
    te = score(test if not SMOKE else test[:50], T_idx)
    np.savez_compressed(OUT, dev_ce=d, test_ce=te); log("saved", OUT)

# ---- second-level LambdaMART (CPU) ----
from ltr import cv_lambdamart, fit_lambdamart
W = np.load(OUT)
def feats(S, C):
    n = len(S); Cf = np.full((n, KC), np.nan, np.float32); Cf[:, :C.shape[1]] = C
    Cf = np.where(np.isnan(Cf), np.nanmin(C, 1, keepdims=True) - 1.0, Cf)
    z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
    rk = lambda x: np.log1p(np.argsort(np.argsort(-x, 1), 1)).astype(np.float32)
    return np.stack([S, rk(S), z(S), Cf, rk(Cf), z(Cf)], 2).astype(np.float32)
Xd, Xt = feats(D_s, W["dev_ce"]), feats(T_s, W["test_ce"])
r10 = lambda I, S: np.mean((np.take_along_axis(I, np.argsort(-S, 1)[:, :10], 1) == g_dev[:, None]).any(1))
base = r10(D_idx, D_s); oof, rounds = cv_lambdamart(Xd, D_idx, g_dev)
log(f"dev R@10: v19 stack {base:.4f} | + v21 CE (5-fold CV) {r10(D_idx, oof):.4f} (rounds {rounds})")
if r10(D_idx, oof) > base:
    m = fit_lambdamart(Xd, D_idx, g_dev, rounds=max(rounds, 30))
    St = m.predict(Xt.reshape(-1, Xt.shape[2])).reshape(len(test), KC)
    np.savez_compressed(CACHE_DIR / "ltr21_scores.npz", dev_idx=D_idx, dev_oof=oof, test_idx=T_idx, test_score=St)
    log("saved ltr21_scores.npz (v21 stack)")
else:
    np.savez_compressed(CACHE_DIR / "ltr21_scores.npz", dev_idx=D_idx, dev_oof=D_s, test_idx=T_idx, test_score=T_s)
    log("v21 CE did not help on dev; ltr21 = v19 stack")
print("DONE", flush=True)
