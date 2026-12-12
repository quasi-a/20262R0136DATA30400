"""
category.py  (added in v07)
Category classifiers on top of frozen embeddings (P2b / P2c / P5b ideas):
  - LabelEmbClassifier: logits = proj(x) . E_label / tau, with E_label initialised from the encoded category
    path texts (label-embedding classifier, P2c Approach 1 / P5b)
  - training with early stopping on a validation split
  - self-training with confident pseudo-labels on unlabeled examples (P2c Approach 2)
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelEmbClassifier(nn.Module):
    def __init__(self, label_emb, tau=0.05, train_labels=True):
        super().__init__()
        d = label_emb.shape[1]
        self.proj = nn.Linear(d, d)
        nn.init.eye_(self.proj.weight); nn.init.zeros_(self.proj.bias)
        self.label = nn.Parameter(torch.tensor(label_emb, dtype=torch.float32), requires_grad=train_labels)
        self.tau = tau

    def forward(self, x):
        return F.normalize(self.proj(x), dim=-1) @ F.normalize(self.label, dim=-1).T / self.tau


def fit_classifier(X, y, label_emb, X_val=None, y_val=None, epochs=50, lr=1e-3, bs=256, patience=5,
                   seed=42, device="cpu", sample_weight=None):
    torch.manual_seed(seed)
    model = LabelEmbClassifier(label_emb).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    wt = torch.ones(len(y)) if sample_weight is None else torch.tensor(sample_weight, dtype=torch.float32)
    g = torch.Generator(); g.manual_seed(seed)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=g)
        for s in range(0, len(perm), bs):
            i = perm[s:s + bs]
            loss = (F.cross_entropy(model(Xt[i].to(device)), yt[i].to(device), reduction="none") * wt[i].to(device)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if X_val is not None:
            acc = (predict_proba(model, X_val, device).argmax(1) == y_val).mean()
            if acc > best:
                best, best_state, bad = acc, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best


@torch.no_grad()
def predict_proba(model, X, device="cpu", bs=4096):
    model.eval()
    out = [F.softmax(model(torch.tensor(X[s:s + bs], dtype=torch.float32, device=device)), 1).cpu().numpy()
           for s in range(0, len(X), bs)]
    return np.concatenate(out)


def self_train(X_lab, y_lab, X_unlab, label_emb, X_val, y_val, rounds=2, threshold=0.9, device="cpu"):
    """Self-training: add unlabeled examples whose max probability >= threshold as pseudo-labelled data."""
    model, acc = fit_classifier(X_lab, y_lab, label_emb, X_val, y_val, device=device)
    print(f"  round 0: val acc={acc:.4f}")
    for r in range(1, rounds + 1):
        P = predict_proba(model, X_unlab, device)
        sel = P.max(1) >= threshold
        X_aug = np.concatenate([X_lab, X_unlab[sel]]); y_aug = np.concatenate([y_lab, P[sel].argmax(1)])
        model, acc = fit_classifier(X_aug, y_aug, label_emb, X_val, y_val, device=device)
        print(f"  round {r}: +{sel.sum():,} pseudo-labelled | val acc={acc:.4f}")
    return model


def level_agreement(Pq, Pi, cand_idx, leaf_to_group=None, chunk=500):
    """P(query and candidate fall into the same taxonomy node) = sum_g P(g|query) P(g|item).
    leaf_to_group: int array [C] mapping each leaf to its group at a coarser level (None = leaf level).
    Computed in chunks because Pi[cand_idx] would be [n, K, C]."""
    if leaf_to_group is not None:
        G = leaf_to_group.max() + 1
        M = np.zeros((len(leaf_to_group), G), np.float32); M[np.arange(len(leaf_to_group)), leaf_to_group] = 1
        Pq, Pi = Pq @ M, Pi @ M
    out = np.zeros(cand_idx.shape, np.float32)
    for a in range(0, len(cand_idx), chunk):
        out[a:a + chunk] = np.einsum("ng,nkg->nk", Pq[a:a + chunk], Pi[cand_idx[a:a + chunk]])
    return out
