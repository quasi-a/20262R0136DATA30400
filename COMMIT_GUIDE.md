# Suggested 10-commit history

Each commit adds one notebook version (and the `src/` module it introduces). Earlier files are never
rewritten, so every commit is runnable on its own. Run the new notebook, upload its submission file to Kaggle,
write the public score into the report table, then commit.

| # | files to add | commit message |
|---|---|---|
| 1 | `README.md`, `.gitignore`, `requirements.txt`, `environment.yml`, `src/data.py`, `notebooks/v01_data_exploration_and_setup.ipynb`, `submissions/.gitkeep` | `v01: data exploration, fixed fit/dev split, random baseline` |
| 2 | `src/bm25.py`, `notebooks/v02_tfidf_bm25_baseline.ipynb` | `v02: TF-IDF and BM25 baselines (sparse-matrix BM25)` |
| 3 | `notebooks/v03_bm25_tuning_and_analysis.ipynb` | `v03: BM25 field weighting + k1/b tuning; reject train-item pruning hypothesis` |
| 4 | `src/dense.py`, `notebooks/v04_dense_zeroshot_hybrid.ipynb` | `v04: zero-shot Contriever (mean of review embeddings) + hybrid RRF` |
| 5 | `src/dense_train.py`, `notebooks/v05_dense_finetune.ipynb` | `v05: contrastive fine-tuning of the bi-encoder with review dropout` |
| 6 | `notebooks/v06_hardneg_selftraining.ipynb` | `v06: hard-negative mining and self-training with pseudo-labelled test queries` |
| 7 | `src/category.py`, `notebooks/v07_category_aware.ipynb` | `v07: category classifiers (label embeddings, self-training) for re-ranking` |
| 8 | `src/rerank.py`, `notebooks/v08_cross_encoder_ltr.ipynb` | `v08: cross-encoder re-ranker fine-tuned with listwise LTR loss` |
| 9 | `src/ltr.py`, `notebooks/v09_ltr_fusion.ipynb` | `v09: LambdaMART fusion of lexical, dense, cross-encoder and category features` |
| 10 | `notebooks/v10_final_pipeline_and_analysis.ipynb`, `run_all.sh`, final `README.md` edits (hardware, runtime, Drive link, scores) | `v10: final pipeline, results summary, case studies, run_all.sh` |

```bash
git init && git remote add origin https://github.com/<Your_GitHub_ID>/20262R0136DATA30400.git
git add README.md .gitignore requirements.txt environment.yml src/data.py notebooks/v01_*.ipynb submissions/.gitkeep
git commit -m "v01: data exploration, fixed fit/dev split, random baseline"
# ... repeat for each row ...
git push -u origin main
```

Tips
* Commit the notebooks **after** running them so the outputs (scores, figures) are visible on GitHub.
* Notebook outputs with long progress bars can make files large; that is fine (< 10 MB each).
* `cache/` and `models/` are git-ignored. If you want the graders to skip training, zip them and put a Google Drive
  link in the README (the guideline allows this).
