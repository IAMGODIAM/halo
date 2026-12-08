#!/usr/bin/env bash
# Candidate #13 — base vs tuned eval driver (runs on the GPU box).
# For each arm (base, tuned) and each seed 617/618/619:
#   1. generate predictions at temperature 0.2 (ft-mistral judge pattern)
#   2. score with eval.py (programmatic, strict)
# Then aggregate per arm and diff base vs tuned.
# Usage: ./run_eval.sh [base_model] [adapter_dir]
#   ./run_eval.sh google/gemma-3-4b-it runs/adapter_seed617
set -euo pipefail
BASE="${1:-google/gemma-3-4b-it}"
ADAPTER="${2:-runs/adapter_seed617}"
for SEED in 617 618 619; do
  python3 generate_predictions.py --model "$BASE" --seed "$SEED" \
    --temperature 0.2 --out "runs/base_seed${SEED}/predictions.jsonl"
  python3 eval.py --predictions "runs/base_seed${SEED}/predictions.jsonl" \
    --arm base --seed "$SEED" --out "runs/base_seed${SEED}/score.json"
  python3 generate_predictions.py --model "$BASE" --adapter "$ADAPTER" \
    --seed "$SEED" --temperature 0.2 \
    --out "runs/tuned_seed${SEED}/predictions.jsonl"
  python3 eval.py --predictions "runs/tuned_seed${SEED}/predictions.jsonl" \
    --arm tuned --seed "$SEED" --out "runs/tuned_seed${SEED}/score.json"
done
python3 eval.py --aggregate runs/base_seed61{7,8,9}/score.json --arm base \
  --out runs/base_aggregate.json
python3 eval.py --aggregate runs/tuned_seed61{7,8,9}/score.json --arm tuned \
  --out runs/tuned_aggregate.json
echo "=== BASE vs TUNED (mean over seeds 617-619, N=500 per seed) ==="
python3 - <<'EOF'
import json
b = json.load(open("runs/base_aggregate.json"))
t = json.load(open("runs/tuned_aggregate.json"))
print(f"base  fully-correct: {b['fully_correct_rate_mean']:.4f}  parse-valid: {b['parse_valid_rate_mean']:.4f}")
print(f"tuned fully-correct: {t['fully_correct_rate_mean']:.4f}  parse-valid: {t['parse_valid_rate_mean']:.4f}")
print(f"delta fully-correct: {t['fully_correct_rate_mean']-b['fully_correct_rate_mean']:+.4f}")
for task in ("classify", "entities", "toolcall"):
    print(f"  {task}: base {b['by_task_mean'][task]:.4f} -> tuned {t['by_task_mean'][task]:.4f}")
EOF
