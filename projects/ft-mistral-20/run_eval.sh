#!/usr/bin/env bash
# Recon #20 — base vs tuned eval driver (repo version).
# Adapted from the frozen-manifest run_eval.sh (sha256 cc17026b…):
#   - runs from the project dir (no box paths);
#   - the adapter defaults to the published Hugging Face repo
#     IAmGodIAm/recon20-api-breaking-change-lora, downloaded on first run
#     (public; pass a local adapter dir as $2 to use a local copy).
# For each arm (base, tuned) and each seed 617/618/619:
#   1. generate predictions at temperature 0.2 (ft-mistral judge pattern)
#   2. score with eval.py (programmatic, deterministic)
# Then aggregate per arm and diff base vs tuned.
# Call-site mode (secondary diagnostic) runs after the classify mode.
# Usage: ./run_eval.sh [base_model] [adapter_dir]
#   ./run_eval.sh mistralai/Ministral-3-8B-Instruct-2512-BF16 adapter
set -euo pipefail
BASE="${1:-mistralai/Ministral-3-8B-Instruct-2512-BF16}"
ADAPTER="${2:-}"
if [ -z "$ADAPTER" ]; then
  if [ -d "adapter" ]; then
    ADAPTER="adapter"
  else
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('IAmGodIAm/recon20-api-breaking-change-lora', local_dir='adapter')"
    ADAPTER="adapter"
  fi
fi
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
  python3 generate_predictions.py --mode callsite --model "$BASE" \
    --seed "$SEED" --out "runs/base_seed${SEED}/callsite.jsonl"
  python3 eval.py --mode callsite \
    --predictions "runs/base_seed${SEED}/callsite.jsonl" \
    --arm base --seed "$SEED" --out "runs/base_seed${SEED}/callsite_score.json"
  python3 generate_predictions.py --mode callsite --model "$BASE" \
    --adapter "$ADAPTER" --seed "$SEED" \
    --out "runs/tuned_seed${SEED}/callsite.jsonl"
  python3 eval.py --mode callsite \
    --predictions "runs/tuned_seed${SEED}/callsite.jsonl" \
    --arm tuned --seed "$SEED" --out "runs/tuned_seed${SEED}/callsite_score.json"
done
python3 eval.py --aggregate runs/base_seed61{7,8,9}/score.json --arm base \
  --out runs/base_aggregate.json
python3 eval.py --aggregate runs/tuned_seed61{7,8,9}/score.json --arm tuned \
  --out runs/tuned_aggregate.json
echo "=== BASE vs TUNED (mean over seeds 617-619, N=300 per seed) ==="
python3 - <<'EOF'
import json
b = json.load(open("runs/base_aggregate.json"))
t = json.load(open("runs/tuned_aggregate.json"))
print(f"base  accuracy: {b['accuracy_mean']:.4f}  macro-F1: {b['macro_f1_mean']:.4f}  "
      f"breaking recall: {b['breaking_recall_mean']:.4f}  "
      f"non-breaking precision: {b['non_breaking_precision_mean']:.4f}")
print(f"tuned accuracy: {t['accuracy_mean']:.4f}  macro-F1: {t['macro_f1_mean']:.4f}  "
      f"breaking recall: {t['breaking_recall_mean']:.4f}  "
      f"non-breaking precision: {t['non_breaking_precision_mean']:.4f}")
print(f"delta accuracy: {t['accuracy_mean']-b['accuracy_mean']:+.4f}  "
      f"delta macro-F1: {t['macro_f1_mean']-b['macro_f1_mean']:+.4f}")
print(f"base  surface: {b['surface_accuracy_mean']:.4f}  fully-correct: {b['fully_correct_rate_mean']:.4f}")
print(f"tuned surface: {t['surface_accuracy_mean']:.4f}  fully-correct: {t['fully_correct_rate_mean']:.4f}")
for arm in ("base", "tuned"):
    cs = [json.load(open(f"runs/{arm}_seed{s}/callsite_score.json")) for s in (617, 618, 619)]
    mean = sum(c["exact_match_rate"] for c in cs) / 3
    print(f"{arm} call-site exact-match (N=39): {mean:.4f}")
EOF
