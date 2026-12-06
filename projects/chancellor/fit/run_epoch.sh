#!/usr/bin/env bash
# Run the Chancellor epoch and then verify the saved adapter in a fresh
# process. Two invocations, sequenced: the trainer must EXIT (releasing
# the GPU) before the verifier loads the base model — in-process and
# child-process verification both OOM'd against the live training
# process on 2026-12-06 (57 GiB / 66 GiB still held).
#
# Usage:
#   bash projects/chancellor/fit/run_epoch.sh [--max-steps N]
# Extra args pass through to the training invocation.
set -u
cd "$(dirname "$0")/../../.." || exit 1

CFG=projects/chancellor/fit/glimmer-sft-h100fit.yaml
DATA=projects/chancellor/data/train.jsonl
EVAL=projects/chancellor/data/eval.jsonl
OUT=checkpoints/chancellor-muse-glimmer-h100fit

python3 projects/chancellor/fit/train_epoch.py \
  --config "$CFG" --data "$DATA" --eval-data "$EVAL" --out "$OUT" "$@"
TRAIN_RC=$?
if [ "$TRAIN_RC" -ne 0 ]; then
  echo "RUN-EPOCH: training failed (rc=$TRAIN_RC) — verification skipped"
  exit "$TRAIN_RC"
fi

python3 projects/chancellor/fit/train_epoch.py \
  --config "$CFG" --data "$DATA" --eval-data "$EVAL" \
  --check-only --adapter "$OUT"
CHECK_RC=$?
if [ "$CHECK_RC" -ne 0 ]; then
  echo "RUN-EPOCH: adapter verification failed (rc=$CHECK_RC)"
  exit "$CHECK_RC"
fi

echo "RUN-EPOCH RESULT verdict=EPOCH_COMPLETE_ADAPTER_VERIFIED out=$OUT"
