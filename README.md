# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of one product, I retrieve the correct product out of 50,000 catalog items (metric: Recall@10).

**Best Kaggle public score: 0.779** (0.77903, submitted on Kaggle as `2022320320_final10.csv`: v19 cross-encoder stacked with v16, then v17 + v13).
`run_all.sh` reproduces it end-to-end (see "How to reproduce").

## My final method

1. **Candidates.** Tuned BM25 (title x5, store x2, k1 = 3, b = 1) and a fine-tuned Contriever bi-encoder are merged with weighted RRF into 100 candidates. The bi-encoder encodes each review separately and averages the five vectors. I trained it in three rounds: InfoNCE with review dropout (v05), hard negatives + pseudo-labelled test queries (v06), and one more round plus category/brand heads trained on frozen embeddings (v14).
2. **Re-ranking features.** Two cross-encoders fine-tuned with a listwise LTR loss (v08, v11), a ColBERT-style late-interaction model (v15), and category/brand agreement (v07, v14).
3. **LambdaMART (v16).** LightGBM `lambdarank` on 41 features, trained on the dev split with 5-fold CV.
4. **Per-review listwise cross-encoder + stacking (v19, on AWS).** A MiniLM-L12 cross-encoder reads one review and the
   product at a time (mean over the 5 reviews), trained with a listwise softmax loss over 16 products including
   same-category look-alikes. A second LambdaMART stacks its score with the v16 score (dev 0.7165 -> 0.7405).
5. **Test deconfliction (v17).** Every test instance is a different product, so products that many test queries rank high at the same time get a penalty (g = 3).
6. **Review-neighbour insertion (v13).** About half of the test products are also training products. If a test query's reviews are very close to a training instance's reviews, I insert that training product into the top-10. The threshold is set without labels (local false-discovery rate with 95% bounds).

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
| v17 | v16 + deconfliction (g = 3) + v13 (best notebook-only result) | 0.761 |
| v18 | 5-fold bi-encoder + LambdaMART on all 20k (AWS) | 0.695 |
| **v19** | **v16 + per-review listwise CE stack + v17 + v13 (final10)** | **0.779** |
| v21 | + v19 CE self-trained with test pseudo labels, re-stacked (final11) | 0.775 |

Dev scores (2,000 held-out training instances, full catalog) are printed in each notebook and log. The summary table for v02 to v09 is `figures/results_table_dev.csv`; the v16 ablation is printed in `notebooks/v16_ltr_fusion_v2.ipynb`.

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
notebooks/     v01 ... v21 and v24, one per step (see below)
scripts/       experiments that run on the AWS GPU notebook (ml.g6.2xlarge, NVIDIA L4)
  aws_v18_kfold.py          5-fold bi-encoder + LambdaMART on all 20k queries (dev R@10 0.658, worse than v16, not used)
  aws_v19_category_ce.py    category-aware multi-task bi-encoder + per-review listwise cross-encoder (final10, 0.779)
  aws_v20_selftrain_ce.py   second cross-encoder (ELECTRA-base) on fit + pseudo-labelled test queries (too slow, stopped)
  aws_v21_selftrain_ce.py   one more round for the v19 cross-encoder with pseudo labels, scored on the stack's top-60
  aws_chain_v21.sh          v21 -> v17 -> v13 (final11)
  aws_v22_second_ce.py      second per-review cross-encoder from scratch (v19 negatives, no pseudo labels), top-100, final stack
  aws_chain_v22.sh          v22 -> v17 -> v13 (final12)
  aws_v23_third_ce.py       third per-review cross-encoder (other seed, description before features), stacked with v22
  aws_chain_v23.sh          v23 -> v17 -> v13 (final13), the last GPU job before the AWS budget ends
  v24_stack.py              stacking + v17 + v13 for the Mac cross-encoder of notebooks/v24_local_ce_mac.ipynb
  aws_stack.py              LambdaMART on v16 + v19 (+ v20) scores, 5-fold CV on dev, falls back to v16 if not better
  aws_pseudo.py             picks the pseudo labels for v20 from the stacked v19 ranking
  aws_v17.py, aws_v13.py    script versions of the v17 / v13 notebooks, so the last steps run on AWS too
  aws_chain_after_v19.sh    runs stack -> v17 -> v13 -> pseudo labels -> v20 -> stack -> v17 -> v13 in one go
logs/          logs of the AWS runs (v18-v21) and of the final10 stacking
cache/ models/ intermediate files (created automatically, not in git)
submissions/   written by the code: one csv per step + the final <studentID>_final.csv (not in git)
figures/       figures and tables made by the notebooks
report/        the report (ACM template): main.tex, report.pdf, and a Korean reading copy
run_all.sh     runs everything in the right order (the only script needed to reproduce the final result)
```

Notebooks: v01 data exploration and split, v02 TF-IDF/BM25, v03 BM25 tuning (and why I did not remove training products from the candidates), v04 zero-shot dense + hybrid, v05 bi-encoder fine-tuning, v06 hard negatives + self-training, v07 category classifiers, v08 cross-encoder LTR, v09 LambdaMART, v10 results and case studies, v11 bigger cross-encoder, v12 stacking, v14 bi-encoder with category heads, v15 late interaction, v16 LambdaMART v2, v17 test deconfliction, v13 neighbour insertion (runs last and writes the final file), v18 5-fold experiment on AWS (not used), v19 / v20 / v21 AWS runs (notebooks with the run logs; the code is in scripts/), v24 the smaller rerun on my Mac (not used).

## The last rounds (v19 to v24)

When I looked at the errors again, 79% of the wrong top-1 products were in the same leaf category as the gold product.
So the category is usually right, and the hard part is telling look-alike products of one category apart.
I also checked using the category as the first filter: keeping only the query's top-10 predicted leaves keeps the
gold for 97.4% of dev queries but needs about 1,300 candidates, and adding a category score to the final ranking
lowered dev R@10. So in v19 I used the category for training instead (lecture: infusing aspects by multi-task learning).

| Model (dev R@10, 2,000 queries) | dev | Kaggle |
|---|---|---|
| v19 bi-encoder with category heads, alone | 0.561 | |
| category filter (top-10 leaves) + that bi-encoder | 0.553 | |
| v19 per-review listwise cross-encoder, alone (top-50) | 0.712 | |
| v16 LambdaMART (41 features) | 0.7165 | |
| stack v16 + v19 cross-encoder | **0.7405** | **0.779** (final10) |
| v20 ELECTRA-base cross-encoder, alone | 0.6605 | stopped |
| v21 CE (one more round, BM25 negatives + test pseudo labels), alone (top-60) | 0.696 | |
| stack v19 stack + v21 CE | 0.7430 | 0.775 (final11) |

* The bi-encoder with category heads was weak, and filtering by category lost more than it gained.
* The per-review cross-encoder is the best single model I have. Reading one review at a time means no review is cut,
  and the listwise loss with same-leaf negatives trains exactly the hard case (look-alike products).
* v20 (a 4x slower ELECTRA-base cross-encoder) saw only 35% of one epoch in 4 h and got 0.66, so I stopped it before
  the 4.6 h of test scoring and used the GPU for v21.
* **v21:** the v19 cross-encoder trains one more round on fit + 2,885 pseudo-labelled test queries
  (stacked top-1 with dev precision >= 0.80 at that confidence, each product once), and scores the top-60 of the
  stacked ranking (before, products that only v16 found had no cross-encoder score).
  It came out weaker alone (0.696 on the stack's top-60), and its training loss went up (1.10 -> 1.27). My reading:
  the extra round used BM25 negatives, which are much easier than v19's (hybrid top-30 + same-leaf look-alikes),
  so the model partly unlearned the hard cases. The stack went up on dev (0.7430) but down on Kaggle (0.775).
  I think the test pseudo labels broke the dev -> test link: a model that saw some test queries in training scores
  test differently from dev, and the dev-trained stacker and the v17 temperature cannot see that.
* **v22:** a second MiniLM-L12 per-review cross-encoder trained from scratch with v19's hard negatives
  and a different seed, **without** test pseudo labels, scored on the stack's top-100, then one LambdaMART over
  [v19 stack, v22 CE] (v21 left out for the reason above). It finished training (18,000 steps, loss 2.57 -> 1.50).
* **v23:** a third cross-encoder (seed 123, description before features), chained after v22.

**What happened to v22 and v23.** My AWS console session expired overnight while v22 was scoring, and the AWS budget
ran out before I could sign in again; after that the account was not allowed to start the notebook instance any more.
So I could not download the v22 / v23 scores or the final12 / final13 files, and they are not in this repository.
The best model in this repository is therefore **final10 (Kaggle 0.779)**, made by `aws_v19_category_ce.py` ->
`aws_stack.py` -> `aws_v17.py` -> `aws_v13.py`.

* **v24 (Mac):** to keep going without AWS, `notebooks/v24_local_ce_mac.ipynb` re-trains the per-review listwise
  cross-encoder on my Mac (Apple GPU), starting from my v11 cross-encoder, scores the v16 top-20 and is stacked by
  `scripts/v24_stack.py` (-> final14). It is smaller than v19 (2.5 h of training instead of 4.75 h, top-20 instead of
  top-50), so I only submit it if dev beats the v19 stack.
  Result: the Mac cross-encoder alone gets dev R@10 0.7025 on the v16 top-20, and stacked with v16 only 0.718
  (v16 0.7165, final10's AWS stack 0.7405). It is far below final10, so I did not submit it. The v16 top-20 holds the
  gold for only 80% of dev queries (v19 scored the hybrid top-50), and 2.5 h of training is about a third of an epoch.

The first full v19 run crashed after 70 minutes of cross-encoder training (a tokenizer truncation error on a
very long review: `only_second` truncation cannot work when the review alone is longer than 384 tokens).
I switched to `longest_first` and restarted; the bi-encoder part was saved, so it did not have to run again.

**Random forest check.** I also tried a random forest and extra trees instead of LambdaMART on the same 41 v16
features (5-fold CV on dev): LambdaMART 0.709, random forest 0.706, extra trees 0.7115, rank blends 0.7075-0.7105.
With 2,000 dev queries the standard error is about 0.01, so these are the same. The final learner is not the
bottleneck; the features are, which is why I spent the GPU time on the cross-encoder.

## How to reproduce

```bash
# 1) environment (Python 3.9+)
conda env create -f environment.yml && conda activate data304-final
#    or: pip install -r requirements.txt
#    macOS: brew install libomp   (LightGBM needs it)

# 2) data: copy the four project files into ./data
cp /path/to/project_release/{catalog.json,train_gold.json,test_queries.json,category_taxonomy.txt} data/

# 3) run everything (best Kaggle result, public 0.779; steps 2-5 need a 24 GB CUDA GPU)
STUDENT_ID=2022320320 bash run_all.sh
# -> submissions/2022320320_final.csv
```

`run_all.sh` runs the notebooks v01-v17, then `aws_v18_kfold.py` with `V18_PREP_ONLY=1` (only the BM25 run and
zero-shot embeddings that v19 needs), `aws_v19_category_ce.py`, `aws_stack.py`, `aws_v17.py` and `aws_v13.py`.
Every step skips outputs that already exist, so it can be restarted after a crash.

Notes:

* Seeds are fixed to 42 everywhere (Python, NumPy, PyTorch, LightGBM) and the fit/dev split is saved in `cache/split.json`.
* The notebooks find the repo root by themselves, so they also run from VS Code.
* I ran v01-v17 on a Mac mini (Apple M6, 32 GB, PyTorch MPS); v04 to v08, v11, v14 and v15 need a GPU (CUDA or MPS), the rest runs on CPU in minutes. I did not time one clean end-to-end run on the Mac. The GPU part of `run_all.sh` took about 9 hours on an AWS ml.g6.2xlarge (NVIDIA L4): v19 about 7.2 hours (bi-encoder 55 min, cross-encoder 4.75 h, scoring 2.5 h), the rest under an hour.
* GPU kernels are not bit-for-bit deterministic, so a rerun of v19 can differ slightly in the last digits even with all seeds fixed.
* I did not upload trained models or caches: every file in `cache/` and `models/` is rebuilt by the code above. (The trained v19 models stayed on the AWS instance, which I could no longer start after the course budget ended.)
* `SMOKE=1` makes the notebooks run with tiny settings, only to check that the code runs (I used it for the notebooks; I did not test it for the whole script).

If something breaks on macOS:
* `Library not loaded: libomp.dylib` -> `brew install libomp`, then restart the kernel.
* MPS out of memory -> lower `batch_size` in v05 / v06 / v14 (32 -> 16) or v15 (16 -> 8).
* I never load PyTorch and LightGBM in the same notebook, because both bring their own OpenMP and the kernel crashed when I did.

## Pretrained models

* `facebook/contriever-msmarco` (CCNet / Wikipedia, fine-tuned on MS MARCO)
* `cross-encoder/ms-marco-MiniLM-L-6-v2`, `cross-encoder/ms-marco-MiniLM-L-12-v2` (MS MARCO)
* `cross-encoder/ms-marco-electra-base` (MS MARCO; only in the stopped v20 run, not in the final result)

None of them was fine-tuned on Amazon product data.

## LLM usage

I did not call any external LLM API (0 of the 1,000 allowed GPT-4o mini calls), and no review text was sent to an external service.
