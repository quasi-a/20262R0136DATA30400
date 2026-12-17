#!/usr/bin/env bash
# Reproduce the final Kaggle submission end-to-end.
# Usage:  STUDENT_ID=20261234 bash run_all.sh
# Every notebook is executed in place (outputs are saved inside the notebooks).
set -euo pipefail
cd "$(dirname "$0")"

export STUDENT_ID="${STUDENT_ID:-studentID}"
for f in data/catalog.json data/train_gold.json data/test_queries.json data/category_taxonomy.txt; do
  [[ -f "$f" ]] || { echo "Missing $f  (copy the project_release files into ./data)"; exit 1; }
done

cd notebooks
# v13 (review-neighbour transfer) runs last: it post-processes the best available ranking (v17 > v16 > v12 > v09).
for nb in v01_*.ipynb v02_*.ipynb v03_*.ipynb v04_*.ipynb v05_*.ipynb v06_*.ipynb v07_*.ipynb v08_*.ipynb v09_*.ipynb v10_*.ipynb v11_*.ipynb v12_*.ipynb v14_*.ipynb v15_*.ipynb v16_*.ipynb v17_*.ipynb v13_*.ipynb; do
  echo "=================== running $nb ==================="
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb"
done
echo "Done. Final submission: submissions/${STUDENT_ID}_final.csv"
