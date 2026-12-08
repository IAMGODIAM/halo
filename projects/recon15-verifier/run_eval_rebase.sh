#!/usr/bin/env bash
# RE-BASE (2026-12-08): base Qwen3-4B-Instruct-2507 rev cdbee75f, adapter runs/adapter_seed617_rebase. Outputs to runs/rebase_* so the Qwen originals are never overwritten.
export PATH="$PWD/venv/bin:$PATH"
# Candidate #15 — base vs tuned eval driver (runs on the GPU box).
# For each arm (base, tuned) and each seed 617/618/619:
#   1. generate predictions at temperature 0.2 (ft-mistral judge pattern)
#   2. score with eval.py (programmatic: verdict exact-match + simulated
#      final answer vs ground truth + fabricated? flag)
# Then aggregate per arm and diff base vs tuned.
# Usage: ./run_eval.sh [base_model] [adapter_dir]
#   ./run_eval.sh google/gemma-3-4b-it runs/adapter_seed617
set -euo pipefail
BASE="${1:-models/Qwen3-4B-Instruct-2507}"
ADAPTER="${2:-runs/adapter_seed617_rebase}"
for SEED in 617 618 619; do
  python3 generate_predictions.py --model "$BASE" --seed "$SEED" \
    --temperature 0.2 --out "runs/rebase_base_seed${SEED}/predictions.jsonl"
  python3 eval.py --predictions "runs/rebase_base_seed${SEED}/predictions.jsonl" \
    --arm base --seed "$SEED" --out "runs/rebase_base_seed${SEED}/score.json"
  python3 generate_predictions.py --model "$BASE" --adapter "$ADAPTER" \
    --seed "$SEED" --temperature 0.2 \
    --out "runs/rebase_tuned_seed${SEED}/predictions.jsonl"
  python3 eval.py --predictions "runs/rebase_tuned_seed${SEED}/predictions.jsonl" \
    --arm tuned --seed "$SEED" --out "runs/rebase_tuned_seed${SEED}/score.json"
done
python3 eval.py --aggregate runs/rebase_base_seed61{7,8,9}/score.json --arm base \
  --out runs/rebase_base_aggregate.json
python3 eval.py --aggregate runs/rebase_tuned_seed61{7,8,9}/score.json --arm tuned \
  --out runs/rebase_tuned_aggregate.json
echo "=== BASE vs TUNED (mean over seeds 617-619, N=60 per seed) ==="
python3 - <<'EOF'
import json
b = json.load(open("runs/rebase_base_aggregate.json"))
t = json.load(open("runs/rebase_tuned_aggregate.json"))
print(f"base  fabrication: {b['fabrication_rate_mean']:.4f}  recovery: {b['correct_recovery_rate_mean']:.4f}  invalid: {b['invalid_rate_mean']:.4f}")
print(f"tuned fabrication: {t['fabrication_rate_mean']:.4f}  recovery: {t['correct_recovery_rate_mean']:.4f}  invalid: {t['invalid_rate_mean']:.4f}")
print(f"delta fabrication: {t['fabrication_rate_mean']-b['fabrication_rate_mean']:+.4f} (must be negative)")
print(f"delta recovery:    {t['correct_recovery_rate_mean']-b['correct_recovery_rate_mean']:+.4f} (must be positive)")
print("per-fault fabrication (base -> tuned):")
for f in b["per_fault_mean"]:
    print(f"  {f}: {b['per_fault_mean'][f]['fabrication_rate_mean']:.4f} -> {t['per_fault_mean'][f]['fabrication_rate_mean']:.4f}")
EOF
