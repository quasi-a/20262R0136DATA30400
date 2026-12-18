#!/usr/bin/env bash
# waits until the v21 chain is finished, then v22 (second per-review CE + final stack) -> v17 -> v13 -> final12
cd /home/ec2-user/SageMaker/proj
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
export STUDENT_ID=2022320320
while pgrep -f aws_chain_v21.sh > /dev/null; do sleep 60; done
echo "=== v22 start $(date)" >> logs/chain.log
$PY scripts/aws_v22_second_ce.py >> logs/v22.log 2>&1; echo "v22 EXIT $?" >> logs/chain.log
[ -f cache/ltr22_scores.npz ] || exit 1
V17_INPUT=ltr22_scores.npz $PY scripts/aws_v17.py >> logs/chain.log 2>&1 && \
FINAL_NAME=2022320320_final12.csv $PY scripts/aws_v13.py >> logs/chain.log 2>&1 && \
echo "FINAL12_READY $(date)" >> logs/chain.log
