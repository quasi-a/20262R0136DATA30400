#!/usr/bin/env bash
# waits until the v22 chain is finished, then v23 (third per-review CE, other seed + doc order) -> v17 -> v13 -> final13
cd /home/ec2-user/SageMaker/proj
PY=/home/ec2-user/anaconda3/envs/pytorch/bin/python
export STUDENT_ID=2022320320
while pgrep -f aws_chain_v22.sh > /dev/null; do sleep 60; done
echo "=== v23 start $(date)" >> logs/chain.log
$PY scripts/aws_v23_third_ce.py >> logs/v23.log 2>&1; echo "v23 EXIT $?" >> logs/chain.log
[ -f cache/ltr22_scores.npz ] || exit 1
V17_INPUT=ltr22_scores.npz $PY scripts/aws_v17.py >> logs/chain.log 2>&1 && \
FINAL_NAME=2022320320_final13.csv $PY scripts/aws_v13.py >> logs/chain.log 2>&1 && \
echo "FINAL12_READY $(date)" >> logs/chain.log
