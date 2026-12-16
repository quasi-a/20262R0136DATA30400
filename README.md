# DATA304 Final Project — Which Product Are These Reviews About?

Given five reviews of the same product, retrieve the correct product among 50,000 catalog items
(metric: Recall@10). Repository: `20262R0136DATA30400`.

**Best Kaggle public score: 0.744** (file: `submissions/<studentID>_final.csv`, produced by `run_all.sh`).

## Final method

A multi-stage retrieve → re-rank → fuse pipeline:

1. **Candidate generation.** A tuned, field-weighted **BM25** (title ×5, store ×2, k1 = 3, b = 1) and an
   **aspect-infused bi-encoder** are fused with weighted reciprocal-rank fusion into 100 candidates.
   The bi-encoder starts from `facebook/contriever-msmarco`. It encodes the five reviews as a set (mean of
   per-review embeddings) and is trained in three rounds:
   * contrastive InfoNCE with in-batch negatives and *review-dropout* augmentation (v05),
   * mined hard negatives and self-training on confidently pseudo-labelled test instances (v06),
   * multi-task learning with category heads (taxonomy levels 1–4) and a brand head (store) (v14).
2. **Re-ranking signals.**
   * a late-interaction model (ColBERT-style MaxSim over review and product tokens) (v15),
   * cross-encoders fine-tuned with a listwise learning-to-rank loss (v08, v11),
   * category and brand agreement predicted by the aspect heads (v14) and by the v07 classifiers.
3. **Fusion.** A **LambdaMART** model (LightGBM `lambdarank`) combines 41 lexical / dense / late-interaction /
   cross-encoder / aspect features. The feature set is chosen by 5-fold cross-validation on the dev split (v16).
4. **Review-neighbour transfer.** Test products overlap with training products. When the most similar
   *training* review set is likely to describe the same product, its gold item is inserted into the top-10. The
   probability is estimated without labels by a local false-discovery-rate calibration with conservative 95%
   bounds; training queries searched against all other training instances form the null distribution (v13).

## Kaggle public scores

| Submission | Kaggle R@10 |
|---|---|
| v09 LambdaMART / v12 stacking | 0.710 |
| v13 review-neighbour transfer on v12 | 0.729 |
| **v16 LambdaMART v2 + v13 (final)** | **0.744** |

Dev results for every version (2,000 held-out training instances, full 50k catalog) are printed in each notebook
and collected in `figures/results_table_dev.csv` (v10) and `cache/v16_ablation.csv` (v16).

## Repository layout

```
data/                 put catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt here
src/                  shared code (the version that added each file is noted in its docstring)
  data.py             loading, cleaning, fit/dev split, Recall@K, submission writer          (v01)
  bm25.py             sparse-matrix BM25 / TF-IDF retrievers                                 (v02)
  dense.py            encoder, dense search, reciprocal-rank fusion, device selection       (v04)
  dense_train.py      contrastive bi-encoder fine-tuning                                     (v05)
  category.py         label-embedding classifiers, self-training                            (v07)
  rerank.py           cross-encoder listwise LTR training / scoring                          (v08)
  ltr.py              LambdaMART fusion (numpy / LightGBM only, never imports torch)         (v09)
  dense_mt.py         aspect-infused multi-task bi-encoder                                   (v14)
  colbert.py          late interaction (MaxSim)                                              (v15)
notebooks/
  v01  data exploration, fixed fit/dev split, random baseline
  v02  TF-IDF and BM25 baselines
  v03  BM25 tuning; rejects the "test products are disjoint from training products" hypothesis
  v04  zero-shot dense retrieval + hybrid
  v05  bi-encoder fine-tuning (InfoNCE, review dropout)
  v06  hard negatives + self-training
  v07  category classifiers
  v08  cross-encoder (listwise LTR)
  v09  LambdaMART fusion
  v10  results summary, error analysis, case studies
  v11  12-layer cross-encoder          v12  stacking
  v14  aspect-infused bi-encoder       v15  late interaction       v16  LambdaMART v2
  v13  review-neighbour transfer (runs last; uses v16 > v12 > v09, whichever exists) -> final file
cache/ models/        intermediate artifacts (created automatically, not in git)
submissions/          <studentID>_vXX_*.csv per version and the final <studentID>_final.csv
figures/              figures and tables used in the report
run_all.sh            runs the whole pipeline in the correct order
```

## How to reproduce

```bash
# 1) environment (Python 3.9+; the course environment plus LightGBM)
conda env create -f environment.yml && conda activate data304-final
#    or: pip install -r requirements.txt
#    macOS only: brew install libomp   (needed by LightGBM)

# 2) data: copy the four project files into ./data
cp /path/to/project_release/{catalog.json,train_gold.json,test_queries.json,category_taxonomy.txt} data/

# 3) run everything (executes the notebooks in place, in order)
bash run_all.sh
# -> submissions/<studentID>_final.csv   (upload this file to Kaggle)
```

* The student ID used in file names is set in `src/data.py` (`STUDENT_ID`); it can be overridden with
  `STUDENT_ID=... bash run_all.sh`.
* Notebooks locate the repository root themselves, so they also run from VS Code or Jupyter in any working
  directory.
* **Reproducibility:** all seeds are fixed to 42 (Python, NumPy, PyTorch with deterministic cuDNN, LightGBM),
  and the fit/dev split is cached in `cache/split.json`.
* **Hardware used:** Mac mini (Apple M6, 32 GB unified memory, PyTorch MPS backend). Total runtime ≈ <fill in>
  hours. v01–v03, v09, v12, v13 and v16 run on CPU in minutes; v04–v08, v11, v14 and v15 need a GPU
  (CUDA or Apple MPS). The code picks the device automatically (CUDA → MPS → CPU) and uses fp16 only on CUDA.
* **Trained models and caches** (to inspect results without retraining): <Google Drive link>.
  Unzip into the repository root, so that `cache/` and `models/` sit next to `src/`.
* `SMOKE=1 bash run_all.sh` runs every notebook with tiny settings. It only checks the code and does not
  produce results.

### Troubleshooting (macOS)
* `Library not loaded: libomp.dylib` → `brew install libomp`, then restart the kernel.
* MPS out of memory → lower `batch_size` in v05 / v06 / v14 (32 → 16), v15 (16 → 8), or `q_per_batch` in v08 / v11.
* PyTorch and LightGBM are never loaded in the same notebook, because each brings its own OpenMP runtime.

## Pretrained models

* `facebook/contriever-msmarco`: pre-trained on CCNet / Wikipedia, fine-tuned on MS MARCO.
* `cross-encoder/ms-marco-MiniLM-L-6-v2` and `cross-encoder/ms-marco-MiniLM-L-12-v2`: MS MARCO passage ranking.
* Optional (not used for the final score): `intfloat/e5-base-v2`, set with `DENSE_MODEL=intfloat/e5-base-v2`.
  It is pre-trained on Reddit, StackExchange, Wikipedia, scientific papers, Common Crawl and news, and
  fine-tuned on NLI, MS MARCO and NQ.

None of these models was fine-tuned on Amazon product data.

## LLM usage

No external LLM API was called (0 of the 1,000 allowed GPT-4o mini calls), and no review text was sent to any
external service.
