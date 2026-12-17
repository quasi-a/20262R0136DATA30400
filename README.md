# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of one product, I retrieve the correct product out of 50,000 catalog items (metric: Recall@10).

**Best Kaggle public score: 0.761** (0.76110) (`submissions/2022320320_final.csv`, made by `run_all.sh`)

## My final method

1. **Candidates.** Tuned BM25 (title x5, store x2, k1 = 3, b = 1) and a fine-tuned Contriever bi-encoder are merged with weighted RRF into 100 candidates. The bi-encoder encodes each review separately and averages the five vectors. I trained it in three rounds: InfoNCE with review dropout (v05), hard negatives + pseudo-labelled test queries (v06), and one more round plus category/brand heads trained on frozen embeddings (v14).
2. **Re-ranking features.** Two cross-encoders fine-tuned with a listwise LTR loss (v08, v11), a ColBERT-style late-interaction model (v15), and category/brand agreement (v07, v14).
3. **LambdaMART (v16).** LightGBM `lambdarank` on 41 features, trained on the dev split with 5-fold CV.
4. **Test deconfliction (v17).** Every test instance is a different product, so products that many test queries rank high at the same time get a penalty (g = 3).
5. **Review-neighbour insertion (v13).** About half of the test products are also training products. If a test query's reviews are very close to a training instance's reviews, I insert that training product into the top-10. The threshold is set without labels (local false-discovery rate with 95% bounds).

## Kaggle public scores

| Step | Submission | Kaggle R@10 |
|---|---|---|
| v02 | BM25 default | 0.435 |
| v03 | BM25 tuned | 0.520 |
| v04 | Dense zero-shot (Contriever) | 0.434 |
| v04 | Hybrid BM25 + zero-shot dense | 0.541 |
| v05 | Dense fine-tuned | 0.608 |
| v05 | Hybrid BM25 + fine-tuned dense | 0.633 |
| v06 | Hybrid + hard negatives + self-training | 0.685 |
| v07 | + category re-rank | 0.688 |
| v08 | Cross-encoder LTR + stage-1 score | 0.698 |
| v09 | LambdaMART fusion | 0.716 |
| v12 | + large cross-encoder stacking | 0.716 |
| v13 | v09 / v12 + review-neighbour insertion | 0.729 / 0.730 |
| v14 | Hybrid BM25 + aspect-infused dense | 0.698 |
| v15 | Late interaction + stage-1 | 0.686 |
| v16 | LambdaMART v2 + v13 | 0.742 |
| v17 | v16 + deconfliction (g = 2), no v13 | 0.750 |
| v17 | v16 + deconfliction (g = 2) + v13 | 0.759 |
| **v17** | **v16 + deconfliction (g = 3) + v13 (final)** | **0.761** |

Dev scores (2,000 held-out training instances, full catalog) are printed in each notebook. The summary table is `figures/results_table_dev.csv` (v02 to v09) and `cache/v16_ablation.csv` (v16).

## Folders

```
data/          put catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt here (not in git)
src/           shared code
  data.py        loading, cleaning, fit/dev split, Recall@K, submission writer   (v01)
  bm25.py        sparse-matrix BM25 / TF-IDF                                      (v02)
  dense.py       encoder, dense search, RRF, device selection                     (v04)
  dense_train.py bi-encoder fine-tuning                                           (v05)
  category.py    category classifiers                                             (v07)
  rerank.py      cross-encoder LTR training / scoring                             (v08)
  ltr.py         LambdaMART (numpy + LightGBM only, no torch)                     (v09)
  dense_mt.py    bi-encoder with category / brand heads                           (v14)
  colbert.py     late interaction (MaxSim)                                        (v15)
  deconflict.py  test-set deconfliction                                           (v17)
notebooks/     v01 ... v18, one per step (see below)
scripts/       experiments that run on the AWS GPU notebook (ml.g6.2xlarge, NVIDIA L4)
  aws_v18_kfold.py          5-fold bi-encoder + LambdaMART on all 20k queries (dev R@10 0.658, worse than v16, not used)
  aws_v19_category_ce.py    category-aware multi-task bi-encoder + per-review listwise cross-encoder (running)
  aws_v20_selftrain_ce.py   second cross-encoder (ELECTRA-base) trained on fit + pseudo-labelled test queries (next)
  aws_stack.py              LambdaMART on v16 + v19 (+ v20) scores, 5-fold CV on dev, falls back to v16 if not better
  aws_pseudo.py             picks the pseudo labels for v20 from the stacked v19 ranking
  aws_v17.py, aws_v13.py    script versions of the v17 / v13 notebooks, so the last steps run on AWS too
  aws_chain_after_v19.sh    runs stack -> v17 -> v13 -> pseudo labels -> v20 -> stack -> v17 -> v13 in one go
cache/ models/ intermediate files (created automatically, not in git)
submissions/   one csv per version + the final <studentID>_final.csv
figures/       figures and tables for the report
run_all.sh     runs everything in the right order
```

Notebooks: v01 data exploration and split, v02 TF-IDF/BM25, v03 BM25 tuning (and why I did not remove training products from the candidates), v04 zero-shot dense + hybrid, v05 bi-encoder fine-tuning, v06 hard negatives + self-training, v07 category classifiers, v08 cross-encoder LTR, v09 LambdaMART, v10 results and case studies, v11 bigger cross-encoder, v12 stacking, v14 bi-encoder with category heads, v15 late interaction, v16 LambdaMART v2, v17 test deconfliction, v13 neighbour insertion (runs last and writes the final file), v18 5-fold experiment on AWS (not used).

## What I am trying now (v19, v20)

When I looked at the errors again, 79% of the wrong top-1 products were in the same leaf category as the gold product.
So the category is usually right, and the hard part is telling look-alike products of one category apart.
I also checked using the category as the first filter: keeping only the query's top-10 predicted leaves keeps the
gold for 97.4% of dev queries but needs about 1,300 candidates, and adding a category score to the final ranking
lowered dev R@10. So in v19 I use the category for training instead:

* **v19 bi-encoder (multi-task).** InfoNCE plus leaf-category heads on the query and product embeddings
  (weight 0.2 decayed to 0). One hard negative per query is another product of the same leaf.
  Dev R@10 0.561 alone (weaker than the v14 encoder, so it is only an extra feature).
  The category-filter pipeline with this encoder gets 0.553 (top-10 leaves), slightly below no filter.
* **v19 cross-encoder (per review, listwise).** Reads one review with the product text, so no review is cut,
  and averages the 5 review scores. Trained with a listwise softmax loss over groups of 16
  (gold + 10 retrieval negatives + 5 same-leaf negatives).
* **v20 second cross-encoder + self-training.** The most confident test queries get pseudo labels (the same share
  of queries as on dev where top-1 precision is >= 0.80, about 3.8%, one product used once). A larger cross-encoder
  (ms-marco-electra-base) is trained with the same per-review listwise loss on fit + these test queries,
  and its score is added as one more feature in the stack.

The first full v19 run crashed after 70 minutes of cross-encoder training (a tokenizer truncation error on a
very long review: `only_second` truncation cannot work when the review alone is longer than 384 tokens).
I switched to `longest_first` and restarted; the bi-encoder part was saved, so it did not have to run again.

The new scores are stacked with the v16 LambdaMART score (5-fold CV on dev), then v17 and v13 run as before.

## How to reproduce

```bash
# 1) environment (Python 3.9+)
conda env create -f environment.yml && conda activate data304-final
#    or: pip install -r requirements.txt
#    macOS: brew install libomp   (LightGBM needs it)

# 2) data: copy the four project files into ./data
cp /path/to/project_release/{catalog.json,train_gold.json,test_queries.json,category_taxonomy.txt} data/

# 3) run everything
STUDENT_ID=2022320320 bash run_all.sh
# -> submissions/2022320320_final.csv
```

Notes:

* Seeds are fixed to 42 everywhere (Python, NumPy, PyTorch, LightGBM) and the fit/dev split is saved in `cache/split.json`.
* The notebooks find the repo root by themselves, so they also run from VS Code.
* I ran everything on a Mac mini (Apple M6, 32 GB, PyTorch MPS). Total time was about <fill in> hours. v04 to v08, v11, v14 and v15 need a GPU (CUDA or MPS). The rest runs on CPU in minutes.
* Trained models and caches (to skip training): <Google Drive link>. Unzip into the repo root so `cache/` and `models/` sit next to `src/`.
* `SMOKE=1 bash run_all.sh` runs everything with tiny settings, only to check that the code runs.

If something breaks on macOS:
* `Library not loaded: libomp.dylib` -> `brew install libomp`, then restart the kernel.
* MPS out of memory -> lower `batch_size` in v05 / v06 / v14 (32 -> 16) or v15 (16 -> 8).
* I never load PyTorch and LightGBM in the same notebook, because both bring their own OpenMP and the kernel crashed when I did.

## Pretrained models

* `facebook/contriever-msmarco` (CCNet / Wikipedia, fine-tuned on MS MARCO)
* `cross-encoder/ms-marco-MiniLM-L-6-v2`, `cross-encoder/ms-marco-MiniLM-L-12-v2` (MS MARCO)

None of them was fine-tuned on Amazon product data.

## LLM usage

I did not call any external LLM API (0 of the 1,000 allowed GPT-4o mini calls), and no review text was sent to an external service.
