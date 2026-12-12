"""
data.py  (added in v01)
Shared data utilities for the DATA304 final project:
  - paths / seeds / config
  - loading catalog, train, test
  - text cleaning and building item / query texts
  - train/dev split (fixed seed, cached)
  - Recall@K evaluation
  - Kaggle submission writer with format checks
"""
import os
import re
import json
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
STUDENT_ID = os.environ.get("STUDENT_ID", 2022320320)   # <-- put your student ID here (or export STUDENT_ID=...)
SEED = 42
TOP_K = 10
N_DEV = 2000                                             # held-out training instances used as a validation set

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
CACHE_DIR = ROOT / "cache"
MODEL_DIR = ROOT / "models"
SUB_DIR = ROOT / "submissions"
FIG_DIR = ROOT / "figures"
for _d in (CACHE_DIR, MODEL_DIR, SUB_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# SMOKE=1 runs every notebook on tiny settings (used only to check that the code runs end-to-end on CPU).
SMOKE = os.environ.get("SMOKE", "0") == "1"


def set_seed(seed=SEED, use_torch=True):
    """Fix random seeds for Python / NumPy / PyTorch (required by the project guideline).
    use_torch=False never imports torch (v09: torch and LightGBM each load their own OpenMP on macOS)."""
    random.seed(seed)
    np.random.seed(seed)
    if not use_torch:
        return
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_all():
    """Return catalog (list), train (list), test (list), taxonomy (list of category paths)."""
    catalog = load_json(DATA_DIR / "catalog.json")
    train = load_json(DATA_DIR / "train_gold.json")
    test = load_json(DATA_DIR / "test_queries.json")
    with open(DATA_DIR / "category_taxonomy.txt", "r", encoding="utf-8") as f:
        taxonomy = [l.strip() for l in f if l.strip()]
    return catalog, train, test, taxonomy


# --------------------------------------------------------------------------
# Text processing
# --------------------------------------------------------------------------
_TAG = re.compile(r"<[^>]+>|\[\[VIDEOID:[^\]]*\]\]")
_WS = re.compile(r"\s+")


def clean_text(t):
    """Remove HTML tags (<br />) and video placeholders ([[VIDEOID:...]]), collapse whitespace."""
    if not t:
        return ""
    return _WS.sub(" ", _TAG.sub(" ", t)).strip()


def item_text(item, title_weight=1, store_weight=1):
    """Concatenate product metadata into one document string.
    title_weight / store_weight repeat these short but very informative fields (lexical field weighting)."""
    parts = [clean_text(item.get("title"))] * title_weight
    parts += [clean_text(item.get("store"))] * store_weight
    parts += [clean_text(item.get("features")), clean_text(item.get("description"))]
    return " ".join(p for p in parts if p)


def review_texts(inst):
    """List of the 5 cleaned review texts of one instance."""
    return [clean_text(r["text"]) for r in inst["reviews"]]


def query_text(inst):
    """All five reviews concatenated into one query string."""
    return " ".join(review_texts(inst))


# --------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------
def make_split(train, n_dev=N_DEV, seed=SEED):
    """Random split of the 20,000 training instances into fit (18,000) and dev (2,000).
    Cached in cache/split.json so that every notebook uses exactly the same split."""
    path = CACHE_DIR / "split.json"
    if path.exists():
        sp = load_json(path)
    else:
        qids = [t["query_id"] for t in train]
        rng = random.Random(seed)
        rng.shuffle(qids)
        sp = {"dev": sorted(qids[:n_dev]), "fit": sorted(qids[n_dev:])}
        with open(path, "w") as f:
            json.dump(sp, f)
    dev_set = set(sp["dev"])
    fit = [t for t in train if t["query_id"] not in dev_set]
    dev = [t for t in train if t["query_id"] in dev_set]
    return fit, dev


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def recall_at_k(ranked, gold, k=10):
    """ranked: list/array of ranked id lists; gold: list of gold ids. Fraction with gold in top-k."""
    return float(np.mean([g in list(r[:k]) for r, g in zip(ranked, gold)]))


def evaluate(ranked, gold, ks=(1, 5, 10, 50, 100), name=None):
    """Recall@k for several k plus MRR@10. Returns a dict and prints one line."""
    out = {}
    for k in ks:
        out[f"R@{k}"] = recall_at_k(ranked, gold, k)
    rr = []
    for r, g in zip(ranked, gold):
        r = list(r[:10])
        rr.append(1.0 / (r.index(g) + 1) if g in r else 0.0)
    out["MRR@10"] = float(np.mean(rr))
    if name:
        print(f"[{name:<32}] " + " | ".join(f"{k}: {v:.4f}" for k, v in out.items()))
    return out


# --------------------------------------------------------------------------
# Submission
# --------------------------------------------------------------------------
def fill_topk(ranked_ids, all_ids, k=TOP_K, rng=None):
    """Make sure a ranked list has k distinct ids (pads with unused catalog ids if needed)."""
    seen, out = set(), []
    for x in ranked_ids:
        if x not in seen:
            seen.add(x)
            out.append(x)
        if len(out) == k:
            return out
    rng = rng or random.Random(SEED)
    while len(out) < k:
        x = all_ids[rng.randrange(len(all_ids))]
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def write_submission(ranked_ids, test, catalog, path):
    """Write Kaggle CSV: query_id,item_id_1..item_id_10 in the original test order, with format checks."""
    import csv
    all_ids = [c["item_id"] for c in catalog]
    id_set = set(all_ids)
    assert len(ranked_ids) == len(test)
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for inst, ranked in zip(test, ranked_ids):
            top = fill_topk(list(ranked), all_ids)
            row = {"query_id": inst["query_id"]}
            row.update({f"item_id_{r}": iid for r, iid in enumerate(top, start=1)})
            w.writerow(row)
    # --- checks (same as the dummy baseline) ---
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == fieldnames
    assert len(rows) == len(test)
    assert [r["query_id"] for r in rows] == [t["query_id"] for t in test]
    for r in rows:
        pred = [r[f"item_id_{k}"] for k in range(1, TOP_K + 1)]
        assert len(set(pred)) == TOP_K and all(p in id_set for p in pred)
    print(f"Saved {len(rows):,} rows -> {path}")
    return path
