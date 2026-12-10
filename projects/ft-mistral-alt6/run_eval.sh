#!/bin/bash
# alt6 eval driver, box-adapted from frozen run-eval.sh (Dec 8, box 1 GPU 7).
# Deltas ONLY: sudo docker (ubuntu lacks docker.sock access on this box class),
# --gpus device=0 (single-GPU box). Paths, image, env identical to Dec 8.
# Usage: run-eval-box.sh <tag> [--adapter <path>]
set -e
TAG="$1"; shift
ADAPTER=""
if [ "$1" = "--adapter" ]; then ADAPTER="$2"; fi
cd /home/ubuntu/alt6-harden
if [ -n "$ADAPTER" ]; then ADAPTER_ARG="--adapter $ADAPTER"; else ADAPTER_ARG=""; fi
sudo docker run --rm --gpus device=0 \
  -v /home/ubuntu/alt6-harden:/home/ubuntu/alt6-harden \
  -v /home/ubuntu/design-ft-mistral/scratch/hf:/home/ubuntu/design-ft-mistral/scratch/hf \
  -e HF_HOME=/home/ubuntu/design-ft-mistral/scratch/hf \
  -e HF_HUB_OFFLINE=1 \
  -w /home/ubuntu/alt6-harden \
  public.ecr.aws/whitecircle/halo:blackwell-1.3.0 \
  python3 eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --revision fb3313d27dd71163eb24636a1845883489b542f2 \
    --eval eval.jsonl --out "predictions-${TAG}.jsonl" $ADAPTER_ARG \
  > "eval-${TAG}.log" 2>&1
echo "eval $TAG exit=$?"
