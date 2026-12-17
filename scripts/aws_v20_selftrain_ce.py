"""v20 — second per-review cross-encoder (ELECTRA-base) with self-training (run on the AWS GPU notebook after v19).

Idea (P2c self-training, applied to ranking): the v19 pipeline is confident about part of the test set. Those
test instances get their top-1 product as a pseudo label (chosen so that the dev precision at the same confidence
is >= 0.8, each product used once). A second, larger cross-encoder (ms-marco-electra-base, 110M) is trained with the
same per-review listwise setup on fit + pseudo-labelled test groups. It sees the test reviews during training, and
as a different model it makes different mistakes from the v19 MiniLM, so both scores go into the stacked ranker.

Input:  cache/v19_scores.npz (candidates), cache/v20_pseudo.json ({"rows": [...], "items": [...]})
Output: models/v20_ce, cache/v20_scores.npz (dev_ce, test_ce on the same candidates as v19)
Usage (from the project root, inside a notebook cell on SageMaker):
    python scripts/aws_v20_selftrain_ce.py >> logs/v20.log 2>&1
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
CE_BASE = "cross-encoder/ms-marco-electra-base"
CE = dict(q_per_step=1, group=16, lr=2e-5, r_len=160, max_len=384, topk=30, max_minutes=10 if SMOKE else 240)

catalog, train, test, taxonomy = load_all()
fit, dev = make_split(train)
all_ids = np.array([c["item_id"] for c in catalog]); id2idx = {x: i for i, x in enumerate(all_ids)}
rows = {t["query_id"]: i for i, t in enumerate(train)}
fit_rows = np.array([rows[t["query_id"]] for t in fit]); gold = np.array([id2idx[t["item_id"]] for t in train])
def doc_text(c):
    return ". ".join(x for x in [clean_text(c["title"]), clean_text(c["store"]), clean_text(c["features"]), clean_text(c["description"])] if x)
DOCS = [doc_text(c) for c in catalog]
V = dict(np.load(CACHE_DIR / "v19_scores.npz"))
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

OUT_DIR = MODEL_DIR / "v20_ce"
if not (OUT_DIR / "config.json").exists():
    ce = AutoModelForSequenceClassification.from_pretrained(CE_BASE).to(DEV).train(); ce.gradient_checkpointing_enable()
    # one example = (reviews, gold item, negative pool)
    ex = []
    for r in fit_rows:
        ex.append((review_texts(train[r]), int(gold[r]), [int(i) for i in BM["tr_idx"][r][:40] if i != gold[r]]))
    for q, it in zip(p_rows, p_items):
        ex.append((review_texts(test[q]), int(it), [int(i) for i in V["test_idx"][q][:30] if i != it]))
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
        if len(hist) % 200 == 0: log(f"v20 step {len(hist)}/{nsteps} loss {np.mean(hist[-200:]):.3f}")
        if (time.time() - t_ce) / 60 > CE["max_minutes"]: break
    ce.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
    log(f"v20 CE trained {len(hist)} steps: loss {np.mean(hist[:100]):.3f} -> {np.mean(hist[-100:]):.3f}")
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
        if q % 2000 == 0: log(f"v20 scoring {q}/{len(insts)}")
    return out

OUT = CACHE_DIR / "v20_scores.npz"
if not OUT.exists():
    dev_insts = [train[rows[q]] for q in V["dev_qids"]]
    d = score(dev_insts if not SMOKE else dev_insts[:50], V["dev_idx"])
    g = np.array([id2idx[t["item_id"]] for t in dev_insts])[:len(d)]
    top = np.take_along_axis(V["dev_idx"][:len(d), :CE["topk"]], np.argsort(-d, 1), 1)
    log(f"v20 CE alone dev R@10 {np.mean((top[:, :10] == g[:, None]).any(1)):.4f}")
    te = score(test if not SMOKE else test[:50], V["test_idx"])
    np.savez_compressed(OUT, dev_ce=d, test_ce=te); log("saved", OUT)
print("DONE", flush=True)
