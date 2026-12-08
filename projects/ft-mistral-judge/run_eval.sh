#!/usr/bin/env bash
# ft-mistral paired eval (bench 15) + holdout (40), GPU 1, blackwell container.
# Runs after the decode_verdict fence-strip patch (see patch_decode.py).
# Each infer run is timed; each run is scored with bench.py after.
# A failed run is logged with rc!=0 and the script continues (runs are independent).
set -u
cd /home/ubuntu/design-ft-mistral
mkdir -p runs scores
IMG=public.ecr.aws/whitecircle/halo:blackwell-1.3.0
ADAPTER=/home/ubuntu/design-ft-mistral/checkpoints/ft-mistral-ministral3-8b-chancellor/checkpoint-36
BASE=/home/ubuntu/design-ft-mistral/base
run_one() { # $1 cases $2 tag $3 seed $4 adapter-or-empty
  local cases="$1" tag="$2" seed="$3" adapter="$4"
  local out="runs/${tag}-${seed}.jsonl"
  local start end rc
  start=$(date +%s)
  if [ -n "$adapter" ]; then
    docker run --rm --gpus '"device=1"' -v /home/ubuntu/design-ft-mistral:/home/ubuntu/design-ft-mistral -w /home/ubuntu/design-ft-mistral "$IMG" python3 staging/infer_ministral.py --model-dir "$BASE" --adapter-dir "$adapter" --seed "$seed" --cases "$cases" --out "$out" > "runs/${tag}-${seed}.stdout" 2> "runs/${tag}-${seed}.stderr"
  else
    docker run --rm --gpus '"device=1"' -v /home/ubuntu/design-ft-mistral:/home/ubuntu/design-ft-mistral -w /home/ubuntu/design-ft-mistral "$IMG" python3 staging/infer_ministral.py --model-dir "$BASE" --seed "$seed" --cases "$cases" --out "$out" > "runs/${tag}-${seed}.stdout" 2> "runs/${tag}-${seed}.stderr"
  fi
  rc=$?
  end=$(date +%s)
  echo "$(date -u +%H:%M:%S) $tag seed $seed rc=$rc wall=$((end-start))s" | tee -a eval-progress.log
}
score_one() { # $1 cases $2 pred $3 out
  python3 staging/bench.py --cases "$1" --predictions "$2" > "$3" 2>&1
  echo "scored $2 -> $3" | tee -a eval-progress.log
}
run_one staging/eval.jsonl base 617 ""
run_one staging/eval.jsonl tuned 617 "$ADAPTER"
run_one staging/eval.jsonl base 618 ""
run_one staging/eval.jsonl tuned 618 "$ADAPTER"
run_one staging/eval.jsonl base 619 ""
run_one staging/eval.jsonl tuned 619 "$ADAPTER"
for seed in 617 618 619; do
  run_one staging/holdout.jsonl holdout-base $seed ""
  run_one staging/holdout.jsonl holdout-tuned $seed "$ADAPTER"
done
for seed in 617 618 619; do
  score_one staging/eval.jsonl runs/base-$seed.jsonl scores/base-$seed.json
  score_one staging/eval.jsonl runs/tuned-$seed.jsonl scores/tuned-$seed.json
  score_one staging/holdout.jsonl runs/holdout-base-$seed.jsonl scores/holdout-base-$seed.json
  score_one staging/holdout.jsonl runs/holdout-tuned-$seed.jsonl scores/holdout-tuned-$seed.json
done
echo "ALL DONE $(date -u +%H:%M:%S)" | tee -a eval-progress.log
