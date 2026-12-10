#!/usr/bin/env bash
# Recon #19 — base vs tuned eval driver (repo version).
# Adapted from the frozen-manifest eval-all.sh (the driver actually run on
# box halo-expansion-recon19-01, 2026-12-09):
#   - runs from the project dir (no box paths);
#   - the adapter defaults to the published Hugging Face repo
#     IAmGodIAm/logsqueezer-gemma-3-4b-lora, downloaded on first run
#     (public; pass a local adapter dir as $2 to use a local copy);
#   - the base defaults to google/gemma-3-4b-it (pinned revision
#     093f9f388b31de276ce2de164bdc2081324b9767 — fetch it before running).
# For each arm (base, tuned) and each seed 617/618/619:
#   1. generate predictions at temperature 0.2 (infer_logsqueezer.py)
#   2. score with eval.py UNMODIFIED (programmatic: failure-line preservation
#      + token ratio + anomaly preservation + manifest accuracy)
# Then aggregate per arm, diff base vs tuned, and check the frozen PASS bar:
#   tuned preserves >=98% of failure lines AND mean token ratio <= 0.50.
# Usage: ./run_eval.sh [base_model] [adapter_dir]
#   ./run_eval.sh google/gemma-3-4b-it adapter
set -euo pipefail
BASE="${1:-google/gemma-3-4b-it}"
ADAPTER="${2:-}"
if [ -z "$ADAPTER" ]; then
  if [ -d "adapter" ]; then
    ADAPTER="adapter"
  else
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('IAmGodIAm/logsqueezer-gemma-3-4b-lora', local_dir='adapter')"
    ADAPTER="adapter"
  fi
fi
for SEED in 617 618 619; do
  python3 infer_logsqueezer.py --model-dir "$BASE" --seed "$SEED" \
    --out "runs/base_seed${SEED}/predictions.jsonl"
  python3 eval.py --predictions "runs/base_seed${SEED}/predictions.jsonl" \
    --arm base --seed "$SEED" --out "runs/base_seed${SEED}/score.json"
  python3 infer_logsqueezer.py --model-dir "$BASE" --adapter-dir "$ADAPTER" \
    --seed "$SEED" --out "runs/tuned_seed${SEED}/predictions.jsonl"
  python3 eval.py --predictions "runs/tuned_seed${SEED}/predictions.jsonl" \
    --arm tuned --seed "$SEED" --out "runs/tuned_seed${SEED}/score.json"
done
python3 eval.py --aggregate runs/base_seed61{7,8,9}/score.json --arm base \
  --out runs/base_aggregate.json
python3 eval.py --aggregate runs/tuned_seed61{7,8,9}/score.json --arm tuned \
  --out runs/tuned_aggregate.json
echo "=== BASE vs TUNED (mean over seeds 617-619, N=60 per seed, 261 failure lines) ==="
python3 - <<'EOF'
import json
b = json.load(open("runs/base_aggregate.json"))
t = json.load(open("runs/tuned_aggregate.json"))
print(f"base  preservation: {b['preservation_rate_mean']:.4f}  ratio: {b['token_ratio_mean']:.4f}  anomaly: {b['anomaly_preservation_rate_mean']:.4f}  manifest: {b['manifest_accuracy_mean']:.4f}  invalid: {b['invalid_rate_mean']:.4f}")
print(f"tuned preservation: {t['preservation_rate_mean']:.4f}  ratio: {t['token_ratio_mean']:.4f}  anomaly: {t['anomaly_preservation_rate_mean']:.4f}  manifest: {t['manifest_accuracy_mean']:.4f}  invalid: {t['invalid_rate_mean']:.4f}")
print(f"delta preservation: {t['preservation_rate_mean']-b['preservation_rate_mean']:+.4f} (must be positive)")
print(f"delta ratio:        {t['token_ratio_mean']-b['token_ratio_mean']:+.4f} (must be negative)")
print("per-kind preservation (base -> tuned):")
for k in b["preservation_rate_per_kind_mean"]:
    print(f"  {k}: {b['preservation_rate_per_kind_mean'][k]:.4f} -> {t['preservation_rate_per_kind_mean'][k]:.4f}  (ratio {b['token_ratio_per_kind_mean'][k]:.4f} -> {t['token_ratio_per_kind_mean'][k]:.4f})")
passed = t['preservation_rate_mean'] >= 0.98 and t['token_ratio_mean'] <= 0.50
print("FROZEN PASS BAR (tuned preservation >= 0.98 AND mean ratio <= 0.50): " + ("PASS" if passed else "FAIL"))
EOF
