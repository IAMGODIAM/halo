# Paired eval driver for ft-inkling: base + tuned x seeds 617/618/619 x
# bench(15) + holdout(40) = 12 invocations.
# Base and tuned run as SEPARATE processes (PEFT in-place wrapping fix:
# never evaluate the tuned adapter and then the "base" in one process).
# IN-BRANCH ADAPTATION (filing lane, 2026-12-10): the box run used
# BASE=/staged/base (thinkingmachines/Inkling-2-Mini @ fcd43a42, verified
# pinned-revision download), ADAPTER=checkpoints/.../checkpoint-36, and
# BENCH/HOLDOUT under staging/. To reproduce in-branch, set BASE to a local
# download of the pinned base revision and ADAPTER to the published HF
# adapter (IAmGodIAm/inkling-2-mini-chancellor-judge), and point BENCH /
# HOLDOUT at projects/ft-inkling-judge/data/eval.jsonl and
# projects/ft-inkling-judge/data/holdout.jsonl. Nothing else changes.
# Run from the workdir root.
#   bash projects/ft-inkling-judge/run_eval.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs
BASE=/staged/base
ADAPTER=checkpoints/ft-inkling-inkling2-mini-chancellor/checkpoint-36
BENCH=staging/data/eval.jsonl
HOLDOUT=staging/holdout.jsonl
for seed in 617 618 619; do
  for arm in base tuned; do
    if [ "$arm" = base ]; then
      python3 projects/ft-inkling-judge/infer_inkling.py --model-dir "$BASE" \
        --seed "$seed" --cases "$BENCH" --out "runs/base-${seed}-bench.jsonl"
      python3 projects/ft-inkling-judge/infer_inkling.py --model-dir "$BASE" \
        --seed "$seed" --cases "$HOLDOUT" --out "runs/base-${seed}-holdout.jsonl"
    else
      python3 projects/ft-inkling-judge/infer_inkling.py --model-dir "$BASE" \
        --adapter-dir "$ADAPTER" \
        --seed "$seed" --cases "$BENCH" --out "runs/tuned-${seed}-bench.jsonl"
      python3 projects/ft-inkling-judge/infer_inkling.py --model-dir "$BASE" \
        --adapter-dir "$ADAPTER" \
        --seed "$seed" --cases "$HOLDOUT" --out "runs/tuned-${seed}-holdout.jsonl"
    fi
  done
done
echo "EVAL DONE"
