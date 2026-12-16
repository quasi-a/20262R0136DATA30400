"""
colbert.py  (added in v15)
Late interaction (lecture 11; ColBERT, SIGIR'20) for review sets.

  query  = token vectors of the five reviews (each review encoded separately, up to q_tok tokens)
  doc    = token vectors of the product text (up to d_len tokens)
  score  = mean over query tokens of  max over document tokens of  cos(q_tok, d_tok)        ("MaxSim")

Query and document are encoded independently (document token vectors can be pre-computed), but every review
token looks for its best-matching product token, so fine details ("16 oz", "glass lid", "set of 6") are matched
token by token instead of being averaged away in one vector. Trained with the listwise in-batch + hard-negative
loss from lecture 10. The mean (instead of ColBERT's sum) keeps scores comparable between review sets of different
lengths.
"""
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from dense import DEVICE, amp_ctx, model_prefixes
from dense_train import ReviewSetDataset


class ColBERT(nn.Module):
    def __init__(self, name_or_path, dim=128, grad_ckpt=False):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name_or_path)
        if grad_ckpt:
            self.enc.gradient_checkpointing_enable()
        self.proj = nn.Linear(self.enc.config.hidden_size, dim, bias=False)

    def tokens(self, enc):
        h = self.enc(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
        return F.normalize(self.proj(h), dim=-1)                       # [n, L, dim]


def group_queries(tok_vecs, tok_mask, seg, B):
    """Concatenate the token vectors of all reviews of each query -> [B, Lq, dim] + mask [B, Lq]."""
    lens = [int(tok_mask[seg == b].sum()) for b in range(B)]
    Lq = max(max(lens), 1); dim = tok_vecs.shape[-1]
    Q = tok_vecs.new_zeros(B, Lq, dim); M = tok_mask.new_zeros(B, Lq)
    for b in range(B):
        v = tok_vecs[seg == b][tok_mask[seg == b].bool()]
        Q[b, :len(v)] = v; M[b, :len(v)] = 1
    return Q, M


def maxsim(Q, QM, D, DM):
    """Q [B, Lq, d], QM [B, Lq], D [N, Ld, d], DM [N, Ld] -> scores [B, N]."""
    s = torch.einsum("bqd,nld->bnql", Q, D)
    s = s.masked_fill(DM[None, :, None, :] == 0, -1e4).max(-1).values       # best doc token per query token
    s = (s * QM[:, None, :]).sum(-1) / QM.sum(-1, keepdim=True).clamp(min=1)
    return s


def train_colbert(init, examples, doc_texts, out_dir, dim=128, epochs=1, batch_size=16, lr=1e-5, temperature=0.05,
                  n_hard=2, min_reviews=3, q_tok=48, d_len=128, proj_lr=1e-3, warmup_ratio=0.06, grad_ckpt=True, max_steps=None,
                  seed=42, device=DEVICE, log_every=50):
    rng = random.Random(seed); torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(init)
    qp, dp = model_prefixes(init)
    model = ColBERT(init, dim, grad_ckpt).to(device).train()

    def collate(batch):
        reviews, seg, gold = [], [], []
        for b, ex in enumerate(batch):
            rv = [r for r in ex["reviews"] if r] or [""]
            k = rng.randint(min(min_reviews, len(rv)), len(rv))
            for r in rng.sample(rv, k):
                reviews.append(qp + r); seg.append(b)
            gold.append(ex["pos"])
        doc_ids = list(gold)
        for ex in batch:
            pool = [h for h in (ex.get("hard") or []) if h != ex["pos"]]
            doc_ids += rng.sample(pool, min(n_hard, len(pool))) if (pool and n_hard) else []
        q = tok(reviews, padding=True, truncation=True, max_length=q_tok, return_tensors="pt")
        d = tok([dp + doc_texts[i] for i in doc_ids], padding=True, truncation=True, max_length=d_len, return_tensors="pt")
        return q, torch.tensor(seg), d, torch.tensor(doc_ids), torch.tensor(gold)

    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(ReviewSetDataset(examples), batch_size=batch_size, shuffle=True, drop_last=True,
                        generator=g, collate_fn=collate)
    total = epochs * len(loader) if max_steps is None else min(max_steps, epochs * len(loader))
    # pre-trained encoder: small lr; new projection layer (random init): large lr
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": lr},
                             {"params": model.proj.parameters(), "lr": proj_lr}], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, math.ceil(total * warmup_ratio), total)
    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp) if use_amp else None
    step, hist = 0, []
    for ep in range(epochs):
        pbar = tqdm(loader, desc=f"ColBERT epoch {ep + 1}/{epochs}")
        for q, seg, d, doc_ids, gold in pbar:
            q, d = q.to(device), d.to(device)
            seg, doc_ids, gold = seg.to(device), doc_ids.to(device), gold.to(device)
            with amp_ctx(device, use_amp):
                qt = model.tokens(q).float(); dt = model.tokens(d).float()
            B = gold.shape[0]
            Q, QM = group_queries(qt, q["attention_mask"].float(), seg, B)
            S = maxsim(Q, QM, dt, d["attention_mask"].float()) / temperature
            same = doc_ids.unsqueeze(0) == gold.unsqueeze(1); same[torch.arange(B), torch.arange(B)] = False
            loss = F.cross_entropy(S.masked_fill(same, -1e4), torch.arange(B, device=device))
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sch.step(); hist.append(loss.item()); step += 1
            if step % log_every == 0:
                pbar.set_postfix(loss=f"{np.mean(hist[-log_every:]):.4f}")
            if step >= total:
                break
        if step >= total:
            break
    torch.save({"state": model.state_dict(), "dim": dim, "init": init, "q_prefix": qp, "d_prefix": dp},
               f"{out_dir}/colbert.pt")
    tok.save_pretrained(out_dir)
    return hist


@torch.no_grad()
def colbert_scores(out_dir, query_reviews, cand_idx, doc_texts, q_tok=48, d_len=128, bs_doc=128, bs_q=16, device=DEVICE):
    """query_reviews: list (per query) of review strings; cand_idx [n, K] -> MaxSim scores [n, K]."""
    ck = torch.load(f"{out_dir}/colbert.pt", map_location="cpu")
    tok = AutoTokenizer.from_pretrained(out_dir)
    model = ColBERT(ck["init"], ck["dim"]); model.load_state_dict(ck["state"]); model.to(device).eval()
    qp, dp = ck["q_prefix"], ck["d_prefix"]
    fp16 = device == "cuda"
    # 1) pre-compute token vectors of every candidate product once (the late-interaction "index")
    items = np.unique(cand_idx); pos = {int(i): j for j, i in enumerate(items)}
    DV = torch.zeros(len(items), d_len, ck["dim"], dtype=torch.float16); DM = torch.zeros(len(items), d_len, dtype=torch.uint8)
    for s in tqdm(range(0, len(items), bs_doc), desc="ColBERT doc tokens"):
        ids = items[s:s + bs_doc]
        enc = tok([dp + doc_texts[i] for i in ids], padding="max_length", truncation=True, max_length=d_len, return_tensors="pt").to(device)
        with amp_ctx(device, fp16):
            v = model.tokens(enc).float()
        DV[s:s + len(ids)] = v.half().cpu(); DM[s:s + len(ids)] = enc["attention_mask"].cpu().to(torch.uint8)
    # 2) score each query against its own candidates
    out = np.zeros(cand_idx.shape, np.float32)
    for s in tqdm(range(0, len(query_reviews), bs_q), desc="ColBERT MaxSim"):
        reviews, seg = [], []
        for b, rv in enumerate(query_reviews[s:s + bs_q]):
            for r in (rv or [""]):
                reviews.append(qp + r); seg.append(b)
        enc = tok(reviews, padding=True, truncation=True, max_length=q_tok, return_tensors="pt").to(device)
        with amp_ctx(device, fp16):
            qt = model.tokens(enc).float()
        Q, QM = group_queries(qt, enc["attention_mask"].float(), torch.tensor(seg, device=device), len(query_reviews[s:s + bs_q]))
        for b in range(Q.shape[0]):
            rows = [pos[int(i)] for i in cand_idx[s + b]]
            D = DV[rows].to(device).float(); M = DM[rows].to(device).float()
            out[s + b] = maxsim(Q[b:b + 1], QM[b:b + 1], D, M)[0].cpu().numpy()
    return out
