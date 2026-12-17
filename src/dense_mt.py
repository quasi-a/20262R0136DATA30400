"""
dense_mt.py  (added in v14)
Aspect-infused bi-encoder (lecture 11, "Infusing user-interested aspects"; MtBERT / TaxoIndex idea).

The retriever is trained with two objectives at once:
  1. relevance  - listwise InfoNCE with in-batch + hard negatives (lecture 10)
  2. aspect discrimination - cross-entropy heads that predict the product's aspects from the SAME embedding:
       cat1..cat4 : the 4 levels of the category taxonomy (query side: from category_path;
                    document side: known for training products only)
       store      : the brand / store (top-K stores; rarer stores are ignored)
     The heads are shared between queries (review sets) and documents (product texts), so the retriever learns
     to extract the same aspect information from either side, and at test time aspects can be predicted for any
     text without annotation.
"""
import json
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from dense import mean_pooling, DEVICE, amp_ctx, model_prefixes
from dense_train import ReviewSetDataset

IGNORE = -100


class MTBiEncoder(nn.Module):
    def __init__(self, name_or_path, aspect_sizes, grad_ckpt=False):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name_or_path)
        if grad_ckpt:
            self.enc.gradient_checkpointing_enable()
        h = self.enc.config.hidden_size
        self.heads = nn.ModuleDict({a: nn.Linear(h, n) for a, n in aspect_sizes.items()})

    def embed(self, enc):
        out = self.enc(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        return mean_pooling(out, enc["attention_mask"])


def build_aspect_labels(catalog, train_insts, clean, store_vocab_size=3000):
    """Returns aspect names, sizes, item label matrix [N_items, A] and a function for query labels.
    Category levels come from the training instances' category_path (only those products are labelled)."""
    stores = [clean(c["store"]).lower() for c in catalog]
    cnt = {}
    for s in stores:
        if s:
            cnt[s] = cnt.get(s, 0) + 1
    vocab = [s for s, _ in sorted(cnt.items(), key=lambda x: -x[1])[:store_vocab_size]]
    s2i = {s: i for i, s in enumerate(vocab)}
    paths = sorted(set(t["category_path"] for t in train_insts))
    levels = {}
    for lv in range(1, 5):
        names = sorted(set(" > ".join(p.split(" > ")[:lv]) for p in paths))
        levels[f"cat{lv}"] = {n: i for i, n in enumerate(names)}
    aspects = ["cat1", "cat2", "cat3", "cat4", "store"]
    sizes = {a: len(levels[a]) for a in aspects[:4]}; sizes["store"] = len(vocab)

    def path_labels(path):
        return [levels[f"cat{lv}"].get(" > ".join(path.split(" > ")[:lv]), IGNORE) for lv in range(1, 5)]

    id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}
    item_lab = np.full((len(catalog), 5), IGNORE, np.int64)
    item_lab[:, 4] = [s2i.get(s, IGNORE) for s in stores]
    for t in train_insts:
        item_lab[id2idx[t["item_id"]], :4] = path_labels(t["category_path"])
    meta = {"aspects": aspects, "sizes": sizes, "store_vocab": vocab,
            "levels": {k: sorted(v, key=v.get) for k, v in levels.items()}}
    return meta, item_lab, path_labels


def make_mt_collate(tok, doc_texts, item_lab, n_hard, min_reviews, q_len, d_len, rng, q_prefix, d_prefix):
    def collate(batch):
        reviews, seg, gold, qlab = [], [], [], []
        for b, ex in enumerate(batch):
            rv = [r for r in ex["reviews"] if r] or [""]
            k = rng.randint(min(min_reviews, len(rv)), len(rv))
            for r in rng.sample(rv, k):
                reviews.append(q_prefix + r); seg.append(b)
            gold.append(ex["pos"]); qlab.append(ex["qlab"])
        doc_ids = list(gold)
        for ex in batch:
            if n_hard > 0:
                pool = [h for h in (ex.get("hard") or []) if h != ex["pos"]]
                doc_ids += rng.sample(pool, min(n_hard, len(pool))) if pool else []
        q = tok(reviews, padding=True, truncation=True, max_length=q_len, return_tensors="pt")
        d = tok([d_prefix + doc_texts[i] for i in doc_ids], padding=True, truncation=True, max_length=d_len, return_tensors="pt")
        return (q, torch.tensor(seg), d, torch.tensor(doc_ids), torch.tensor(gold),
                torch.tensor(np.array(qlab)), torch.tensor(item_lab[doc_ids]))
    return collate


def train_mt_biencoder(init, examples, doc_texts, item_lab, meta, out_dir, epochs=1, batch_size=32, lr=1e-5,
                       temperature=0.05, n_hard=2, min_reviews=3, q_len=128, d_len=256, aspect_weight=0.1,
                       head_lr=1e-3, warmup_ratio=0.06, grad_ckpt=True, max_steps=None, seed=42, device=DEVICE, log_every=50):
    """examples: dicts {reviews, pos, hard, qlab (len-5 int list)}."""
    rng = random.Random(seed); torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(init)
    q_prefix, d_prefix = model_prefixes(init)
    model = MTBiEncoder(init, meta["sizes"], grad_ckpt=grad_ckpt).to(device).train()
    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(ReviewSetDataset(examples), batch_size=batch_size, shuffle=True, drop_last=True, generator=g,
                        collate_fn=make_mt_collate(tok, doc_texts, item_lab, n_hard, min_reviews, q_len, d_len, rng, q_prefix, d_prefix))
    total = epochs * len(loader) if max_steps is None else min(max_steps, epochs * len(loader))
    # the encoder is already trained (small lr); the aspect heads start from random weights and need a much
    # larger learning rate, otherwise they barely move in one epoch
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": lr},
                             {"params": model.heads.parameters(), "lr": head_lr}], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, math.ceil(total * warmup_ratio), total)
    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    aspects = meta["aspects"]
    step, hist = 0, {"rank": [], "aspect": []}
    for ep in range(epochs):
        pbar = tqdm(loader, desc=f"MT epoch {ep + 1}/{epochs}")
        for q, seg, d, doc_ids, gold, qlab, dlab in pbar:
            q, d = q.to(device), d.to(device)
            seg, doc_ids, gold, qlab, dlab = seg.to(device), doc_ids.to(device), gold.to(device), qlab.to(device), dlab.to(device)
            with amp_ctx(device, use_amp):
                r = model.embed(q).float(); de = model.embed(d).float()
            B = gold.shape[0]
            qe = torch.zeros(B, r.shape[1], device=device).index_add_(0, seg, r)
            qe = qe / torch.bincount(seg, minlength=B).clamp(min=1).unsqueeze(1)
            # 1) relevance: listwise InfoNCE
            logits = F.normalize(qe, dim=-1) @ F.normalize(de, dim=-1).T / temperature
            same = doc_ids.unsqueeze(0) == gold.unsqueeze(1); same[torch.arange(B), torch.arange(B)] = False
            l_rank = F.cross_entropy(logits.masked_fill(same, -1e4), torch.arange(B, device=device))
            # 2) aspect discrimination: shared heads on query and document embeddings
            l_asp, n_terms = 0.0, 0
            for a_i, a in enumerate(aspects):
                for emb, lab in ((qe, qlab[:, a_i]), (de, dlab[:, a_i])):
                    if (lab != IGNORE).any():
                        l_asp = l_asp + F.cross_entropy(model.heads[a](emb), lab, ignore_index=IGNORE); n_terms += 1
            l_asp = l_asp / max(n_terms, 1)
            loss = l_rank + aspect_weight * l_asp
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sch.step()
            hist["rank"].append(l_rank.item()); hist["aspect"].append(float(l_asp.detach()) if torch.is_tensor(l_asp) else float(l_asp)); step += 1
            if step % log_every == 0:
                pbar.set_postfix(rank=f"{np.mean(hist['rank'][-log_every:]):.3f}", aspect=f"{np.mean(hist['aspect'][-log_every:]):.3f}")
            if step >= total:
                break
        if step >= total:
            break
    model.enc.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    torch.save(model.heads.state_dict(), f"{out_dir}/aspect_heads.pt")
    with open(f"{out_dir}/aspect_meta.json", "w") as f:
        json.dump({"aspects": meta["aspects"], "sizes": meta["sizes"]}, f)
    with open(f"{out_dir}/prefix.json", "w") as f:
        json.dump({"query": q_prefix, "doc": d_prefix}, f)
    return hist


@torch.no_grad()
def predict_aspects(model_dir, E, bs=4096, device="cpu"):
    """Apply the trained aspect heads to mean-pooled embeddings E [n, h] -> {aspect: probs [n, C]} (float16)."""
    meta = json.load(open(f"{model_dir}/aspect_meta.json"))
    h = E.shape[1]
    heads = nn.ModuleDict({a: nn.Linear(h, n) for a, n in meta["sizes"].items()})
    heads.load_state_dict(torch.load(f"{model_dir}/aspect_heads.pt", map_location="cpu")); heads.eval().to(device)
    out = {}
    for a in meta["aspects"]:
        P = [F.softmax(heads[a](torch.tensor(E[s:s + bs], dtype=torch.float32, device=device)), 1).cpu().numpy().astype(np.float16)
             for s in range(0, len(E), bs)]
        out[a] = np.concatenate(P)
    return out


def fit_heads_frozen(out_dir, Xq, yq, Xd, yd, meta, epochs=8, lr=1e-3, bs=512, seed=42, device="cpu"):
    """Decoupled variant: train the aspect heads on FROZEN embeddings (queries: mean of raw review embeddings,
    documents: raw product embeddings), so the retrieval embedding is shaped by the ranking loss only.
    Labels use IGNORE (-100) where an aspect is unknown. Saves the heads next to the encoder."""
    torch.manual_seed(seed)
    h = Xq.shape[1]
    heads = nn.ModuleDict({a: nn.Linear(h, n) for a, n in meta["sizes"].items()}).to(device)
    X = torch.tensor(np.concatenate([Xq, Xd]), dtype=torch.float32)
    Y = torch.tensor(np.concatenate([yq, yd]), dtype=torch.long)
    opt = torch.optim.AdamW(heads.parameters(), lr=lr, weight_decay=1e-4)
    g = torch.Generator(); g.manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=g); tot = 0.0
        for s in range(0, len(X), bs):
            i = perm[s:s + bs]; x = X[i].to(device); y = Y[i].to(device); loss = 0.0; n = 0
            for a_i, a in enumerate(meta["aspects"]):
                if (y[:, a_i] != IGNORE).any():
                    loss = loss + F.cross_entropy(heads[a](x), y[:, a_i], ignore_index=IGNORE); n += 1
            loss = loss / max(n, 1)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach()) * len(i)
        print(f"  heads epoch {ep + 1}/{epochs}: loss {tot / len(X):.3f}")
    torch.save(heads.cpu().state_dict(), f"{out_dir}/aspect_heads.pt")
    with open(f"{out_dir}/aspect_meta.json", "w") as f:
        json.dump({"aspects": meta["aspects"], "sizes": meta["sizes"]}, f)
