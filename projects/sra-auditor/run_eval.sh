#!/usr/bin/env bash
# Recon #17 — TUNED-REWORK eval (adapter checkpoint-86, 3 seeds, GPU 3, blackwell container).
# Same pattern as run-baseline.sh; adapter via --adapter-dir.
set -u
cd /home/ubuntu/sra17-self-report-auditor
mkdir -p runs scores
IMG=public.ecr.aws/whitecircle/halo:blackwell-1.3.0
BASE=/home/ubuntu/sra17-self-report-auditor/base/gemma-3-4b-it
ADAPTER=/home/ubuntu/sra17-self-report-auditor/checkpoints/sra-gemma-3-4b-rework/checkpoint-86
run_one() { # $1 seed
  local seed="$1" out="runs/tuned-rework-${seed}.jsonl"
  local start end rc
  start=$(date +%s)
  docker run --rm --gpus '"device=3"' \
    -v /home/ubuntu/sra17-self-report-auditor:/home/ubuntu/sra17-self-report-auditor \
    -w /home/ubuntu/sra17-self-report-auditor "$IMG" \
    python3 scripts/infer_sra.py --model-dir "$BASE" --adapter-dir "$ADAPTER" --seed "$seed" --out "$out" \
    > "runs/tuned-rework-${seed}.stdout" 2> "runs/tuned-rework-${seed}.stderr"
  rc=$?
  end=$(date +%s)
  echo "$(date -u +%H:%M:%S) tuned seed $seed rc=$rc wall=$((end-start))s" | tee -a eval-progress.log
}
for seed in 617 618 619; do
  run_one "$seed"
done
python3 scripts/score_eval.py --pred runs/tuned-rework-617.jsonl --pred runs/tuned-rework-618.jsonl --pred runs/tuned-rework-619.jsonl --out scores/tuned-rework.json 2>&1 | tee scores/tuned-rework.stdout
echo "TUNED-REWORK DONE $(date -u +%H:%M:%S)" | tee -a eval-progress.log
