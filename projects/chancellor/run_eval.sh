#!/usr/bin/env bash
# Paired base-vs-adapter evaluation for the Chancellor Protocol Judge.
# Requires the competition image on a GPU node with staged checkpoints.
#   BASE_DIR    staged base model snapshot   (default /staged/base)
#   ADAPTER_DIR staged LoRA adapter          (default /staged/adapter)
#   OUT_DIR     where predictions/metrics go (default ./eval-out)
set -euo pipefail
cd "$(dirname "$0")/../.."
BASE_DIR="${BASE_DIR:-/staged/base}"
ADAPTER_DIR="${ADAPTER_DIR:-/staged/adapter}"
OUT_DIR="${OUT_DIR:-eval-out}"
mkdir -p "$OUT_DIR"
for seed in 617 618 619; do
  python projects/chancellor/infer.py --model-dir "$BASE_DIR" --seed "$seed" --out "$OUT_DIR/base-$seed.jsonl"
  python projects/chancellor/infer.py --model-dir "$BASE_DIR" --adapter-dir "$ADAPTER_DIR" --seed "$seed" --out "$OUT_DIR/tuned-$seed.jsonl"
  for arm in base tuned; do
    python projects/chancellor/bench.py --predictions "$OUT_DIR/$arm-$seed.jsonl" > "$OUT_DIR/$arm-$seed-metrics.json"
  done
done
