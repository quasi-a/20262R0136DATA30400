# %% [markdown]
# # v17 — Test-set one-to-one deconfliction
#
# **Observation.** With the v16 LambdaMART ranking, **41% of test queries share their top-1 item with another test query**
# (dev: 6.6%, because dev is 10x smaller). Test products are all different, so in every shared group at most one query can be right.
#
# **Method.** Per query softmax over the top-100 LTR scores (temperature *T* calibrated on dev by NLL), then
# `score' = log P(i|q) − g · log(1 + Σ_{q'≠q} P(i|q'))`, with claims summed over **test queries only**.
#
# **Why we trust it without test labels.** The dev split (2,000 queries) is too small to show the effect, so we simulated it
# at test scale: all 20,000 training queries (also 20,000 distinct products) ranked by an unbiased BM25 and by the v14 encoder.
# R@10 rose 0.498 → 0.560 (BM25) and, for the 2,000 unseen dev queries inside the 20k pool, 0.6435 → 0.6800 (dense, T = NLL-calibrated, g = 2).
# One pass was better than iterating; g ∈ [1.5, 3] all helped.

# %%
import sys, os
from pathlib import Path
def find_root():
    here = Path.cwd()
    for p in [here, *here.parents]:
        if (p / "src" / "data.py").exists():
            return p
    for f in here.glob("*/src/data.py"):
        return f.parent.parent
    raise FileNotFoundError("src/data.py not found - open the repository folder (20262R0136DATA30400) in VS Code / Jupyter.")
ROOT = find_root()
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT / "notebooks")
import json, collections
import numpy as np
from data import *
from deconflict import calibrate_temperature, deconflict
set_seed(42, use_torch=False)   # fixed seeds (this step uses no PyTorch)

G = float(os.environ.get("V17_G", "3.0"))
catalog, train, test, taxonomy = load_all()
fit, dev = make_split(train)
all_ids = np.array([c["item_id"] for c in catalog]); id2idx = {x: i for i, x in enumerate(all_ids)}
dev_gold = np.array([id2idx[t["item_id"]] for t in dev])
rk = dict(np.load(CACHE_DIR / os.environ.get("V17_INPUT", "ltr2_scores.npz")))
print("v17 input:", os.environ.get("V17_INPUT", "ltr2_scores.npz"))

# %% [markdown]
# ## A. How often do test queries collide?

# %%
def top1_shared(I, S):
    t1 = I[np.arange(len(I)), S.argmax(1)]; c = collections.Counter(t1)
    return np.mean([c[x] > 1 for x in t1])
print(f"top-1 shared with another query — dev: {top1_shared(rk['dev_idx'], rk['dev_oof']):.3f}, test: {top1_shared(rk['test_idx'], rk['test_score']):.3f}")

# %% [markdown]
# ## B. Calibrate the temperature on dev (out-of-fold LTR scores)

# %%
T, nll = calibrate_temperature(rk["dev_oof"], rk["dev_idx"], dev_gold)
print(f"calibrated T = {T:.3f} (dev NLL {nll:.3f})")

# %% [markdown]
# ## C. Apply to test (claims from test queries only)

# %%
new_test = deconflict(rk["test_score"], rk["test_idx"], T, g=G, n_items=len(all_ids))
old_top = np.take_along_axis(rk["test_idx"], np.argsort(-rk["test_score"], 1)[:, :10], 1)
new_top = np.take_along_axis(rk["test_idx"], np.argsort(-new_test, 1)[:, :10], 1)
changed = np.mean([len(set(a) ^ set(b)) > 0 for a, b in zip(old_top, new_top)])
print(f"queries whose top-10 set changed: {changed:.3f}; top-1 shared after: {top1_shared(rk['test_idx'], new_test):.3f}")

out = dict(rk); out["test_score"] = new_test.astype(np.float32)          # dev_oof unchanged (v13 calibrates on it)
np.savez_compressed(CACHE_DIR / "ltr3_scores.npz", **out)
json.dump({"T": T, "g": G, "changed_top10": float(changed)}, open(CACHE_DIR / "v17_config.json", "w"), indent=1)

ranked = np.take_along_axis(rk["test_idx"], np.argsort(-new_test, 1), 1)[:, :10]
write_submission(all_ids[ranked].tolist(), test, catalog, SUB_DIR / f"{STUDENT_ID}_v17_deconflict.csv")
print("saved ltr3_scores.npz + submission; next: run v13 (it now reads ltr3_scores.npz first)")
