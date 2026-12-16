"""
dense_train.py  (added in v05)
Contrastive fine-tuning of a bi-encoder for review-set -> product retrieval (P4c style, written as a plain
PyTorch loop so every design choice is visible).

Query encoder: each review is encoded separately, mean pooled, and the review embeddings of one instance are
averaged (set encoder). Document encoder: same weights (Contriever is a shared-weight bi-encoder).

Loss (InfoNCE / MultipleNegativesRankingLoss):
    L = - log  exp(s(q_i, d_i+)/tau) / sum_j exp(s(q_i, d_j)/tau)
with s = cosine similarity, d_j = all positives in the batch (in-batch negatives) + optional hard negatives.

Data augmentation ("review dropout"): at every step each instance keeps a random subset of 3-5 of its
reviews in random order, so the model learns from many different review sets of the same product.
"""
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from dense import mean_pooling, DEVICE, amp_ctx, model_prefixes
import json


class BiEncoder(nn.Module):
    def __init__(self, name_or_path, grad_ckpt=False):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name_or_path)
        if grad_ckpt:
            self.enc.gradient_checkpointing_enable()

    def embed(self, enc):
        h = self.enc(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        return mean_pooling(h, enc["attention_mask"])


class ReviewSetDataset(Dataset):
    """examples: list of dicts {reviews: [str], pos: int (catalog index), hard: list[int] or None}"""
    def __init__(self, examples):
        self.ex = examples

    def __len__(self):
        return len(self.ex)

    def __getitem__(self, i):
        return self.ex[i]


def make_collate(tok, doc_texts, n_hard, min_reviews, q_len, d_len, rng, q_prefix="", d_prefix=""):
    def collate(batch):
        reviews, seg, docs, doc_ids, gold = [], [], [], [], []
        for b, ex in enumerate(batch):
            rv = [r for r in ex["reviews"] if r] or [""]
            k = rng.randint(min(min_reviews, len(rv)), len(rv))
            for r in rng.sample(rv, k):
                reviews.append(q_prefix + r); seg.append(b)
            gold.append(ex["pos"])
        doc_ids = list(gold)                                    # positives first (in-batch negatives)
        for ex in batch:
            if n_hard > 0:
                pool = [h for h in (ex.get("hard") or []) if h != ex["pos"]]
                doc_ids += rng.sample(pool, min(n_hard, len(pool))) if pool else []
        q = tok(reviews, padding=True, truncation=True, max_length=q_len, return_tensors="pt")
        d = tok([d_prefix + doc_texts[i] for i in doc_ids], padding=True, truncation=True, max_length=d_len, return_tensors="pt")
        return q, torch.tensor(seg), d, torch.tensor(doc_ids), torch.tensor(gold)
    return collate


def train_biencoder(model_name, examples, doc_texts, out_dir, epochs=2, batch_size=32, lr=2e-5,
                    temperature=0.05, n_hard=0, min_reviews=3, q_len=128, d_len=256, warmup_ratio=0.06,
                    grad_ckpt=True, max_steps=None, seed=42, log_every=50, device=DEVICE):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    q_prefix, d_prefix = model_prefixes(model_name)
    model = BiEncoder(model_name, grad_ckpt=grad_ckpt).to(device).train()
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(ReviewSetDataset(examples), batch_size=batch_size, shuffle=True, drop_last=True,
                        generator=g, collate_fn=make_collate(tok, doc_texts, n_hard, min_reviews, q_len, d_len, rng, q_prefix, d_prefix))
    total = epochs * len(loader) if max_steps is None else min(max_steps, epochs * len(loader))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, math.ceil(total * warmup_ratio), total)
    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    step, hist = 0, []
    for ep in range(epochs):
        pbar = tqdm(loader, desc=f"epoch {ep + 1}/{epochs}")
        for q, seg, d, doc_ids, gold in pbar:
            q, d = q.to(device), d.to(device)
            seg, doc_ids, gold = seg.to(device), doc_ids.to(device), gold.to(device)
            with amp_ctx(device, use_amp):
                r = model.embed(q).float()                       # [n_reviews, dim]
                de = model.embed(d).float()                      # [n_docs, dim]
            B = gold.shape[0]
            qe = torch.zeros(B, r.shape[1], device=device).index_add_(0, seg, r)
            qe = qe / torch.bincount(seg, minlength=B).clamp(min=1).unsqueeze(1)     # mean of review embeddings
            qe, de = F.normalize(qe, dim=-1), F.normalize(de, dim=-1)
            logits = qe @ de.T / temperature                     # [B, n_docs]
            # mask false negatives: another column that is the same product as my gold item
            same = (doc_ids.unsqueeze(0) == gold.unsqueeze(1))
            same[torch.arange(B), torch.arange(B)] = False
            logits = logits.masked_fill(same, -1e4)
            loss = F.cross_entropy(logits, torch.arange(B, device=device))
            opt.zero_grad(set_to_none=True)
            if scaler is not None:                               # CUDA: fp16 with loss scaling
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:                                                # MPS / CPU: float32
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sch.step()
            hist.append(loss.item()); step += 1
            if step % log_every == 0:
                pbar.set_postfix(loss=f"{np.mean(hist[-log_every:]):.4f}")
            if step >= total:
                break
        if step >= total:
            break
    model.enc.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    with open(f"{out_dir}/prefix.json", "w") as f:            # so the fine-tuned checkpoint keeps E5 prefixes
        json.dump({"query": q_prefix, "doc": d_prefix}, f)
    return hist
