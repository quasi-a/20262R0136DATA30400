#!/usr/bin/env bash
# Runs on the AWS notebook right after v19 (same blocking cell): assemble -> final10, pseudo labels -> v20 -> assemble -> final11.
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export STUDENT_ID=2022320320
echo "=== chain start (v19 finished) $(date)" >> logs/chain.log
[ -f cache/v19_scores.npz ] || { echo "v19 failed, stop" >> logs/chain.log; exit 1; }
echo "=== v19 done, assembling final10 $(date)" >> logs/chain.log
$PY scripts/stack.py >> logs/chain.log 2>&1 && \
V17_INPUT=ltr19_scores.npz $PY scripts/v17.py >> logs/chain.log 2>&1 && \
(cd notebooks && FINAL_NAME=2022320320_final10.csv $PY ../scripts/v13.py >> ../logs/chain.log 2>&1) && \
echo "FINAL10_READY $(date)" >> logs/chain.log || { echo "assembly v19 failed" >> logs/chain.log; exit 1; }
$PY scripts/pseudo.py >> logs/chain.log 2>&1 || exit 1
echo "=== v20 start $(date)" >> logs/chain.log
$PY scripts/v20_selftrain_ce.py >> logs/v20.log 2>&1; echo "v20 EXIT $?" >> logs/chain.log
[ -f cache/v20_scores.npz ] || exit 1
USE_V20=1 $PY scripts/stack.py >> logs/chain.log 2>&1 && \
V17_INPUT=ltr20_scores.npz $PY scripts/v17.py >> logs/chain.log 2>&1 && \
(cd notebooks && FINAL_NAME=2022320320_final11.csv $PY ../scripts/v13.py >> ../logs/chain.log 2>&1) && \
echo "FINAL11_READY $(date)" >> logs/chain.log
