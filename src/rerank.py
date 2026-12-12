"""
rerank.py  (added in v08)
Cross-encoder re-ranker fine-tuned with a listwise learning-to-rank objective (P4b stage 2 + fine-tuning).

Input pair:  [CLS] review_1 | review_2 | ... | review_5 [SEP] title. store. features [SEP]
Each review is cut to its first `words_per_review` words so that all five reviews fit next to the product.

Listwise loss (ListNet top-1 / softmax cross-entropy): for each query we score a group of G candidates
(1 positive + G-1 hard negatives from the first-stage ranking) and minimise
    L = - log  exp(s(q, d+)) / sum_{d in group} exp(s(q, d))
which directly optimises putting the true product above its strongest competitors.
"""
import math
import random
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from dense import DEVICE, amp_ctx


def ce_query(reviews, words_per_review=45):
    return " | ".join(" ".join(r.split()[:words_per_review]) for r in reviews if r)


def ce_doc(item, clean):
    return ". ".join(p for p in [clean(item["title"]), clean(item["store"]),
                                 clean(item["features"]), clean(item["description"])] if p)


def train_cross_encoder(model_name, queries, gold, cands, doc_texts, out_dir, group=8, q_per_batch=8,
                        epochs=1, lr=2e-5, max_len=384, neg_depth=30, warmup_ratio=0.1, max_steps=None,
                        seed=42, device=DEVICE):
    """queries: list[str]; gold: list[int]; cands: int array [n, >=neg_depth] of first-stage candidates."""
    rng = random.Random(seed); torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1).to(device).train()
    n = len(queries)
    steps_per_epoch = n // q_per_batch
    total = epochs * steps_per_epoch if max_steps is None else min(max_steps, epochs * steps_per_epoch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, math.ceil(total * warmup_ratio), total)
    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    step, hist = 0, []
    for ep in range(epochs):
        order = list(range(n)); rng.shuffle(order)
        pbar = tqdm(range(steps_per_epoch), desc=f"CE epoch {ep + 1}")
        for b in pbar:
            qs, ds = [], []
            for qi in order[b * q_per_batch:(b + 1) * q_per_batch]:
                pool = [int(c) for c in cands[qi][:neg_depth] if c != gold[qi]]
                negs = rng.sample(pool, min(group - 1, len(pool)))
                while len(negs) < group - 1:                      # (rare) pad with random products
                    negs.append(rng.randrange(len(doc_texts)))
                for d in [gold[qi]] + negs:
                    qs.append(queries[qi]); ds.append(doc_texts[d])
            enc = tok(qs, ds, padding=True, truncation="longest_first", max_length=max_len, return_tensors="pt").to(device)
            with amp_ctx(device, use_amp):
                logits = model(**enc).logits.view(-1, group).float()
            loss = F.cross_entropy(logits, torch.zeros(logits.shape[0], dtype=torch.long, device=device))
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sch.step()
            hist.append(loss.item()); step += 1
            if step % 50 == 0:
                pbar.set_postfix(loss=f"{np.mean(hist[-50:]):.4f}")
            if step >= total:
                break
        if step >= total:
            break
    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    return hist


@torch.no_grad()
def ce_score(model_dir, queries, cand_idx, doc_texts, max_len=384, batch_size=256, device=DEVICE):
    """Score every (query, candidate) pair. cand_idx [n, K] -> scores [n, K]."""
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    n, K = cand_idx.shape
    pairs = [(i, k) for i in range(n) for k in range(K)]
    lens = np.array([len(queries[i]) + len(doc_texts[cand_idx[i, k]]) for i, k in pairs])
    order = np.argsort(-lens)
    out = np.zeros(n * K, np.float32)
    for s in tqdm(range(0, len(order), batch_size), desc="CE scoring"):
        ids = order[s:s + batch_size]
        qs = [queries[pairs[j][0]] for j in ids]
        ds = [doc_texts[cand_idx[pairs[j][0], pairs[j][1]]] for j in ids]
        enc = tok(qs, ds, padding=True, truncation="longest_first", max_length=max_len, return_tensors="pt").to(device)
        with amp_ctx(device, device == "cuda"):
            out[ids] = model(**enc).logits.view(-1).float().cpu().numpy()
    return out.reshape(n, K)
