#!/usr/bin/env bash
# alt2 eval driver — runs all 6 evals sequentially on GPU 3, one container
# each (proven #14 pattern: docker-direct, --gpus "device=0", lane at /ck,
# HF_HUB_OFFLINE=1; NO CUDA_VISIBLE_DEVICES — inside the container the GPU
# is remapped to index 0).
# Order: base seeds 617/618/619 first (measure the base), then tuned
# adapters checkpoint-36 per seed. Greedy decoding (temperature 0) in
# scripts/infer_alt2.py, per the frozen metric.
set -uo pipefail
cd /home/ubuntu/alt2-failure-mode
IMG=public.ecr.aws/whitecircle/halo:blackwell-1.3.0
run_eval() { # $1=tag(base|tuned) $2=seed $3=adapter path or empty
  local tag=$1 seed=$2 adapter=$3
  local out="/ck/runs/${tag}-seed-${seed}/preds.jsonl"
  local log="runs/${tag}-seed-${seed}.log"
  echo "=== ${tag} seed ${seed} adapter=${adapter:-none} $(date -u +%H:%M:%S) ===" | tee -a eval-driver.log
  if [ -n "$adapter" ]; then
    docker run --rm --name "alt2-eval-${tag}-${seed}" --gpus "device=0" \
      --ipc=host --shm-size=128g -v /home/ubuntu/alt2-failure-mode:/ck \
      -e HF_HUB_OFFLINE=1 -w /workspace "$IMG" \
      python3 /ck/scripts/infer_alt2.py --seed "$seed" \
      --adapter "$adapter" --out "$out" > "$log" 2>&1
  else
    docker run --rm --name "alt2-eval-${tag}-${seed}" --gpus "device=0" \
      --ipc=host --shm-size=128g -v /home/ubuntu/alt2-failure-mode:/ck \
      -e HF_HUB_OFFLINE=1 -w /workspace "$IMG" \
      python3 /ck/scripts/infer_alt2.py --seed "$seed" \
      --out "$out" > "$log" 2>&1
  fi
  local rc=$?
  echo "=== ${tag} seed ${seed} rc=$rc $(date -u +%H:%M:%S) ===" | tee -a eval-driver.log
  tail -1 "$log" | tee -a eval-driver.log
  return $rc
}
run_eval base 617 ""
run_eval base 618 ""
run_eval base 619 ""
run_eval tuned 617 /ck/checkpoints/alt2-seed617/checkpoint-36
run_eval tuned 618 /ck/checkpoints/alt2-seed618/checkpoint-36
run_eval tuned 619 /ck/checkpoints/alt2-seed619/checkpoint-36
echo "ALL-EVALS-DONE $(date -u +%H:%M:%S)" | tee -a eval-driver.log
