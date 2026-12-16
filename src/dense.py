"""
dense.py  (added in v04)
Dense retrieval utilities (P2a / P4b style):
  - Encoder: HuggingFace encoder + mean pooling (Contriever uses mean pooling)
  - encode texts / encode the 5 reviews of each instance separately
  - exact top-k search with torch matrix products
  - weighted reciprocal-rank fusion (P4b hybrid retriever)
"""
import contextlib
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModel

def get_device():
    """CUDA GPU -> Apple Silicon GPU (MPS) -> CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = get_device()


def amp_ctx(device, enabled=True):
    """fp16 autocast only on CUDA; MPS / CPU run in float32."""
    if enabled and device == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()


def model_prefixes(name_or_path):
    """E5 models expect 'query: ' / 'passage: ' prefixes. Fine-tuned checkpoints store theirs in prefix.json."""
    p = Path(str(name_or_path)) / "prefix.json"
    if p.exists():
        d = json.load(open(p))
        return d["query"], d["doc"]
    if "e5" in str(name_or_path).lower():
        return "query: ", "passage: "
    return "", ""


def mean_pooling(last_hidden_state, attention_mask):
    m = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    return (last_hidden_state * m).sum(1) / m.sum(1).clamp(min=1e-9)


class Encoder:
    def __init__(self, name_or_path, device=DEVICE, fp16=True):
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModel.from_pretrained(name_or_path).to(device).eval()
        self.device = device
        self.fp16 = fp16 and device == "cuda"
        self.q_prefix, self.d_prefix = model_prefixes(name_or_path)

    @torch.no_grad()
    def encode(self, texts, max_len=256, batch_size=128, desc="encode", kind="doc"):
        """Mean-pooled embeddings (float32 numpy). Texts are sorted by length for fast batching.
        kind='query' / 'doc' adds the model's prefix (E5); no-op for Contriever."""
        pre = self.q_prefix if kind == "query" else self.d_prefix
        if pre:
            texts = [pre + t for t in texts]
        order = np.argsort([-len(t) for t in texts])
        out = np.zeros((len(texts), self.model.config.hidden_size), np.float32)
        for s in tqdm(range(0, len(texts), batch_size), desc=desc):
            ids = order[s:s + batch_size]
            enc = self.tok([texts[i] for i in ids], padding=True, truncation=True,
                           max_length=max_len, return_tensors="pt").to(self.device)
            with amp_ctx(self.device, self.fp16):
                h = self.model(**enc).last_hidden_state
            out[ids] = mean_pooling(h.float(), enc["attention_mask"]).cpu().numpy()
        return out

    def encode_reviews(self, insts, review_fn, max_len=128, batch_size=256):
        """Encode every review separately -> array [n_instances, 5, dim]."""
        flat = [r for t in insts for r in review_fn(t)]
        E = self.encode(flat, max_len=max_len, batch_size=batch_size, desc="encode reviews", kind="query")
        return E.reshape(len(insts), -1, E.shape[1])


def l2norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


@torch.no_grad()
def dense_search(Q, D, k=200, batch=1024, device=DEVICE):
    """Exact inner-product search. Q [n, d], D [N, d] numpy -> (idx [n,k] int32, scores [n,k] float32)."""
    Dt = torch.tensor(D, device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
    I, S = [], []
    for s in range(0, len(Q), batch):
        q = torch.tensor(Q[s:s + batch], device=device, dtype=Dt.dtype)
        sc = (q @ Dt.T).float()
        v, i = sc.topk(min(k, sc.shape[1]), dim=1)
        I.append(i.cpu().numpy().astype(np.int32)); S.append(v.cpu().numpy())
    return np.concatenate(I), np.concatenate(S)


def pair_scores(Q, D, cand_idx):
    """Inner product of each query with its own candidates: Q [n,d], D [N,d], cand_idx [n,K] -> [n,K]."""
    return np.einsum("nd,nkd->nk", Q, D[cand_idx])


def rrf_fuse(runs, weights, k_out=200, c=0.0):
    """Weighted reciprocal rank fusion (P4b): score(d) = sum_i w_i / (c + rank_i(d)).
    runs: list of index arrays [n, K_i]. Returns fused idx [n, k_out] and fused scores."""
    n = runs[0].shape[0]
    I = np.full((n, k_out), -1, np.int64); S = np.zeros((n, k_out), np.float32)
    for q in range(n):
        sc = {}
        for run, w in zip(runs, weights):
            for r, d in enumerate(run[q], start=1):
                sc[d] = sc.get(d, 0.0) + w / (c + r)
        top = sorted(sc.items(), key=lambda x: -x[1])[:k_out]
        I[q, :len(top)] = [d for d, _ in top]; S[q, :len(top)] = [v for _, v in top]
    return I, S
