#!/bin/bash
# 8-K Event Classifier — reproduce the eval (all 6 arms, base + tuned, seeds 617-619).
# Run from projects/ft-mistral-8k/ with the base model staged at
# models/Ministral-3-8B-Instruct-2512-BF16 and the three LoRA adapters at
# runs/adapter_seed{617,618,619}. Writes runs/{base,tuned}_seed{617,618,619}.jsonl
# plus .score.json files. Needs 1 GPU, ~9 minutes on 1x B200.
set -e
B=models/Ministral-3-8B-Instruct-2512-BF16
for S in 617 618 619; do
  echo "=== base seed $S $(date -u) ==="
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} ./venv/bin/python eval.py --base $B --seed $S --out runs/base_seed$S.jsonl 2>&1 | tail -25
done
for S in 617 618 619; do
  echo "=== tuned seed $S $(date -u) ==="
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} ./venv/bin/python eval.py --base $B --adapter runs/adapter_seed$S --seed $S --out runs/tuned_seed$S.jsonl 2>&1 | tail -25
done
echo "ALL EVAL DONE $(date -u)"
