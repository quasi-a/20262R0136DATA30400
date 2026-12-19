"""v24 stacking (CPU): v16 LambdaMART score + the Mac per-review cross-encoder (cache/v24_scores.npz),
5-fold CV on dev, then v17 deconfliction and v13 neighbour insertion -> submissions/2022320320_final14.csv.
Run from the project root after notebooks/v24_local_ce_mac.ipynb:  python scripts/v24_stack.py"""
import os, sys, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from data import load_all, make_split, CACHE_DIR
from ltr import cv_lambdamart, fit_lambdamart

catalog, train, test, _ = load_all(); fit, dev = make_split(train)
id2idx = {c["item_id"]: i for i, c in enumerate(catalog)}
g_dev = np.array([id2idx[t["item_id"]] for t in dev])
L16 = np.load(CACHE_DIR / "ltr2_scores.npz")
def order(I, S): o = np.argsort(-S, 1); return np.take_along_axis(I, o, 1), np.take_along_axis(S, o, 1)
D_idx, D_s = order(L16["dev_idx"], L16["dev_oof"]); T_idx, T_s = order(L16["test_idx"], L16["test_score"])
W = np.load(CACHE_DIR / "v24_scores.npz"); ce_dev, ce_test = W["dev_ce"], W["test_ce"]
def feats(S, C):
    K = S.shape[1]; Cf = np.full((len(S), K), np.nan, np.float32); Cf[:, :C.shape[1]] = C
    Cf = np.where(np.isnan(Cf), np.nanmin(C, 1, keepdims=True) - 1.0, Cf)
    z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
    rk = lambda x: np.log1p(np.argsort(np.argsort(-x, 1), 1)).astype(np.float32)
    return np.stack([S, rk(S), z(S), Cf, rk(Cf), z(Cf)], 2).astype(np.float32)
r10 = lambda I, S: float(np.mean((np.take_along_axis(I, np.argsort(-S, 1), 1)[:, :10] == g_dev[:, None]).any(1)))
top = np.take_along_axis(D_idx[:, :ce_dev.shape[1]], np.argsort(-ce_dev, 1), 1)
print(f"v24 CE alone on v16 top-{ce_dev.shape[1]}: dev R@10 {float(np.mean((top[:, :10] == g_dev[:, None]).any(1))):.4f}")
Xd, Xt = feats(D_s, ce_dev), feats(T_s, ce_test)
oof, rounds = cv_lambdamart(Xd, D_idx, g_dev)
print(f"dev R@10: v16 {r10(D_idx, D_s):.4f} | v16 + v24 CE stack (5-fold CV) {r10(D_idx, oof):.4f} (rounds {rounds}); final10's AWS stack was 0.7405")
if r10(D_idx, oof) > r10(D_idx, D_s):
    m = fit_lambdamart(Xd, D_idx, g_dev, rounds=max(rounds, 30))
    St = m.predict(Xt.reshape(-1, Xt.shape[2])).reshape(Xt.shape[:2])
    np.savez_compressed(CACHE_DIR / "ltr24_scores.npz", dev_idx=D_idx, dev_oof=oof, test_idx=T_idx, test_score=St)
else:
    np.savez_compressed(CACHE_DIR / "ltr24_scores.npz", dev_idx=D_idx, dev_oof=D_s, test_idx=T_idx, test_score=T_s)
env = dict(os.environ, V17_INPUT="ltr24_scores.npz", STUDENT_ID="2022320320", FINAL_NAME="2022320320_final14.csv")
for s in ["scripts/aws_v17.py", "scripts/aws_v13.py"]:
    r = subprocess.run([sys.executable, s], cwd=ROOT, env=env, capture_output=True, text=True)
    print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if "Warning" not in l and "warn" not in l)[-2500:])
