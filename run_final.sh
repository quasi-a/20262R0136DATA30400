#!/usr/bin/env bash
# Reproduce my best Kaggle submission (final10, public 0.779).
# Usage:  STUDENT_ID=2022320320 bash run_final.sh
# Needs a CUDA GPU with >= 24 GB for step 3 (I used an AWS ml.g6.2xlarge, NVIDIA L4); about 9 h in total on that GPU
# after run_all.sh. Every step skips work whose output already exists in cache/ or models/, so it can be restarted.
set -euo pipefail
cd "$(dirname "$0")"
export STUDENT_ID="${STUDENT_ID:-2022320320}"
PY="${PYTHON:-python}"

# 1) notebooks v01-v17: BM25, dense models, cross-encoders, LambdaMART v16 (cache/ltr2_scores.npz), v17, v13
bash run_all.sh

# 2) BM25 top-200 for all queries + zero-shot Contriever embeddings (the first part of v18 only)
V18_PREP_ONLY=1 $PY scripts/aws_v18_kfold.py

# 3) v19: category-aware multi-task bi-encoder + per-review listwise cross-encoder -> cache/v19_scores.npz
$PY scripts/aws_v19_category_ce.py

# 4) stack v16 + v19 (LambdaMART, 5-fold CV on dev) -> cache/ltr19_scores.npz
$PY scripts/aws_stack.py

# 5) test deconfliction (g = 3) and review-neighbour insertion -> submissions/${STUDENT_ID}_final.csv
V17_INPUT=ltr19_scores.npz $PY scripts/aws_v17.py
$PY scripts/aws_v13.py
echo "Done: submissions/${STUDENT_ID}_final.csv (this is the file I submitted as ${STUDENT_ID}_final10.csv, Kaggle 0.779)"
