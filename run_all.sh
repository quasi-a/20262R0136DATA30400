#!/usr/bin/env bash
# Reproduce my best Kaggle submission (public 0.779) end-to-end.
# Usage:  STUDENT_ID=2022320320 bash run_all.sh
# Step 1 runs the notebooks in place (outputs are saved inside them). Steps 2-5 run on any GPU PyTorch supports
# (CUDA or Apple MPS; CPU works but is very slow). I ran them on one NVIDIA L4 (24 GB) in about 9 hours.
# Every step skips outputs that already exist in cache/ or
# models/, so the script can be restarted after a crash.
set -euo pipefail
cd "$(dirname "$0")"
export STUDENT_ID="${STUDENT_ID:-2022320320}"
PY="${PYTHON:-python}"

for f in data/catalog.json data/train_gold.json data/test_queries.json data/category_taxonomy.txt; do
  [[ -f "$f" ]] || { echo "Missing $f  (copy the project_release files into ./data)"; exit 1; }
done

# 1) notebooks v01-v17: BM25, dense models, cross-encoders, LambdaMART v16 (cache/ltr2_scores.npz), v17, v13
cd notebooks
for nb in v01_*.ipynb v02_*.ipynb v03_*.ipynb v04_*.ipynb v05_*.ipynb v06_*.ipynb v07_*.ipynb v08_*.ipynb v09_*.ipynb v10_*.ipynb v11_*.ipynb v12_*.ipynb v14_*.ipynb v15_*.ipynb v16_*.ipynb v17_*.ipynb v13_*.ipynb; do
  echo "=================== running $nb ==================="
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"
done
cd ..

# 2) BM25 top-200 for all queries + zero-shot Contriever embeddings (only the first part of v18)
V18_PREP_ONLY=1 $PY scripts/v18_kfold.py

# 3) v19: category-aware multi-task bi-encoder + per-review listwise cross-encoder -> cache/v19_scores.npz
$PY scripts/v19_category_ce.py

# 4) stack v16 + v19 (LambdaMART, 5-fold CV on dev) -> cache/ltr19_scores.npz
$PY scripts/stack.py

# 5) test deconfliction (g = 3) and review-neighbour insertion -> submissions/${STUDENT_ID}_final.csv
V17_INPUT=ltr19_scores.npz $PY scripts/v17.py
$PY scripts/v13.py
echo "Done: submissions/${STUDENT_ID}_final.csv"
