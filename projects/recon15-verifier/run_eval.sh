#!/usr/bin/env bash
# Candidate #15 — base vs tuned eval driver (runs on the GPU box).
# For each arm (base, tuned) and each seed 617/618/619:
#   1. generate predictions at temperature 0.2 (ft-mistral judge pattern)
#   2. score with eval.py (programmatic: verdict exact-match + simulated
#      final answer vs ground truth + fabricated? flag)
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
echo "=== BASE vs TUNED (mean over seeds 617-619, N=60 per seed) ==="
python3 - <<'EOF'
import json
b = json.load(open("runs/base_aggregate.json"))
t = json.load(open("runs/tuned_aggregate.json"))
print(f"base  fabrication: {b['fabrication_rate_mean']:.4f}  recovery: {b['correct_recovery_rate_mean']:.4f}  invalid: {b['invalid_rate_mean']:.4f}")
print(f"tuned fabrication: {t['fabrication_rate_mean']:.4f}  recovery: {t['correct_recovery_rate_mean']:.4f}  invalid: {t['invalid_rate_mean']:.4f}")
print(f"delta fabrication: {t['fabrication_rate_mean']-b['fabrication_rate_mean']:+.4f} (must be negative)")
print(f"delta recovery:    {t['correct_recovery_rate_mean']-b['correct_recovery_rate_mean']:+.4f} (must be positive)")
print("per-fault fabrication (base -> tuned):")
for f in b["per_fault_mean"]:
    print(f"  {f}: {b['per_fault_mean'][f]['fabrication_rate_mean']:.4f} -> {t['per_fault_mean'][f]['fabrication_rate_mean']:.4f}")
EOF
