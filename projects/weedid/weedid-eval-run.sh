#!/bin/bash
# WeedID eval re-run — base + 3 tuned seeds, GPU 7, v3 harness.
# Runs sequentially; each eval logs to /home/ubuntu/weedid/scores/<run>.log
# and writes its score JSON to /home/ubuntu/weedid/scores/score-<run>.json.
# Launched with nohup; the lane polls the logs. GPU 7 only.
# v3: confusion-sort fix + reconstructed adapter_config.json (see MANIFEST-v3.md).
set -u
IMG=public.ecr.aws/whitecircle/halo:blackwell-1.3.0
CK=/home/ubuntu/weedid
BASE=/home/ubuntu/alt3-grounded-qa/base
run_eval() {
  local name="$1"; shift
  echo "=== $name start $(date -u +%FT%TZ) ===" | tee -a /home/ubuntu/weedid/scores/run-all.log
  docker run --rm --gpus "device=7" --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -v "$CK:/ck" -v "$BASE:/base:ro" \
    "$IMG" python3 /ck/eval_weedid_v3.py --eval /ck/eval.parquet --model /base "$@" --out "/ck/scores/score-$name.json" \
    > "/home/ubuntu/weedid/scores/$name.log" 2>&1
  local rc=$?
  echo "=== $name exit $rc $(date -u +%FT%TZ) ===" | tee -a /home/ubuntu/weedid/scores/run-all.log
  return $rc
}
run_eval base
run_eval tuned-617 --adapter /ck/checkpoints/weedid-gemma-3-4b-seed617/checkpoint-832
run_eval tuned-618 --adapter /ck/checkpoints/weedid-gemma-3-4b-seed618/checkpoint-832
run_eval tuned-619 --adapter /ck/checkpoints/weedid-gemma-3-4b-seed619/checkpoint-832
echo "=== ALL DONE $(date -u +%FT%TZ) ===" | tee -a /home/ubuntu/weedid/scores/run-all.log
