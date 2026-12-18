#!/usr/bin/env bash
# v21 (self-trained v19 cross-encoder on the stacked candidates) -> v17 -> v13 -> final11
cd /home/ec2-user/SageMaker/proj
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
export STUDENT_ID=2022320320
echo "=== v21 start $(date)" >> logs/chain.log
$PY scripts/aws_v21_selftrain_ce.py >> logs/v21.log 2>&1; echo "v21 EXIT $?" >> logs/chain.log
[ -f cache/ltr21_scores.npz ] || exit 1
V17_INPUT=ltr21_scores.npz $PY scripts/aws_v17.py >> logs/chain.log 2>&1 && \
FINAL_NAME=2022320320_final11.csv $PY scripts/aws_v13.py >> logs/chain.log 2>&1 && \
echo "FINAL11_READY $(date)" >> logs/chain.log
