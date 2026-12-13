#!/usr/bin/env bash
# Candidate #15 re-base — base vs tuned eval driver, clean-checkout runnable.
# Run from the repo root (any cwd works; paths resolve from this script):
#   bash projects/recon15-verifier/run_eval_rebase.sh [base_dir] [adapter_dir]
# With no args it fetches the pinned base and pinned adapter from Hugging
# Face (public repos, no token needed) via huggingface_hub.snapshot_download.
# Pass local checkpoint dirs as $1/$2 (or BASE_MODEL / ADAPTER_DIR env) to
# use already-staged checkpoints instead. Needs 1 GPU and vLLM, or
# transformers+peft (generate_predictions.py picks vLLM when installed).
# For each arm (base, tuned) and each seed 617/618/619: generate predictions
# at temperature 0.2, score with eval.py, then aggregate and diff.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUNS_DIR="$SCRIPT_DIR/runs"

BASE_REPO="Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION="cdbee75f17c01a7cc42f958dc650907174af0554"
ADAPTER_REPO="IAmGodIAm/recon15-tool-failure-verifier-lora-rebase"
ADAPTER_REVISION="1be022b922c884fcd5cc929b3d5ee65534a9fdb0"

if [ -n "${PYTHON:-}" ]; then
  : # caller-chosen interpreter wins
elif [ -x "$REPO_ROOT/venv/bin/python3" ]; then
  PYTHON="$REPO_ROOT/venv/bin/python3"
else
  PYTHON="python3"
fi

fetch_pinned() { # $1=repo_id $2=revision -> prints local snapshot path
  "$PYTHON" - "$1" "$2" <<'PYEOF'
import sys
try:
    from huggingface_hub import snapshot_download
except ImportError:
    sys.exit("huggingface_hub is required to fetch pinned checkpoints; "
             "install it or pass local checkpoint dirs as arguments")
print(snapshot_download(sys.argv[1], revision=sys.argv[2]))
PYEOF
}

BASE="${1:-${BASE_MODEL:-}}"
ADAPTER="${2:-${ADAPTER_DIR:-}}"
if [ -z "$BASE" ]; then
  echo "fetching pinned base $BASE_REPO@$BASE_REVISION" >&2
  BASE="$(fetch_pinned "$BASE_REPO" "$BASE_REVISION")"
fi
if [ -z "$ADAPTER" ]; then
  echo "fetching pinned adapter $ADAPTER_REPO@$ADAPTER_REVISION" >&2
  ADAPTER="$(fetch_pinned "$ADAPTER_REPO" "$ADAPTER_REVISION")"
fi
echo "base:    $BASE" >&2
echo "adapter: $ADAPTER" >&2

mkdir -p "$RUNS_DIR"
for SEED in 617 618 619; do
  "$PYTHON" "$SCRIPT_DIR/generate_predictions.py" --model "$BASE" --seed "$SEED" \
    --temperature 0.2 --out "$RUNS_DIR/rebase_base_seed${SEED}/predictions.jsonl"
  "$PYTHON" "$SCRIPT_DIR/eval.py" --predictions "$RUNS_DIR/rebase_base_seed${SEED}/predictions.jsonl" \
    --arm base --seed "$SEED" --out "$RUNS_DIR/rebase_base_seed${SEED}/score.json"
  "$PYTHON" "$SCRIPT_DIR/generate_predictions.py" --model "$BASE" --adapter "$ADAPTER" \
    --seed "$SEED" --temperature 0.2 \
    --out "$RUNS_DIR/rebase_tuned_seed${SEED}/predictions.jsonl"
  "$PYTHON" "$SCRIPT_DIR/eval.py" --predictions "$RUNS_DIR/rebase_tuned_seed${SEED}/predictions.jsonl" \
    --arm tuned --seed "$SEED" --out "$RUNS_DIR/rebase_tuned_seed${SEED}/score.json"
done
"$PYTHON" "$SCRIPT_DIR/eval.py" --aggregate \
  "$RUNS_DIR/rebase_base_seed617/score.json" \
  "$RUNS_DIR/rebase_base_seed618/score.json" \
  "$RUNS_DIR/rebase_base_seed619/score.json" \
  --arm base --out "$RUNS_DIR/rebase_base_aggregate.json"
"$PYTHON" "$SCRIPT_DIR/eval.py" --aggregate \
  "$RUNS_DIR/rebase_tuned_seed617/score.json" \
  "$RUNS_DIR/rebase_tuned_seed618/score.json" \
  "$RUNS_DIR/rebase_tuned_seed619/score.json" \
  --arm tuned --out "$RUNS_DIR/rebase_tuned_aggregate.json"
echo "=== BASE vs TUNED (mean over seeds 617-619, N=60 per seed) ==="
"$PYTHON" - "$RUNS_DIR" <<'EOF'
import json, sys
runs = sys.argv[1]
b = json.load(open(f"{runs}/rebase_base_aggregate.json"))
t = json.load(open(f"{runs}/rebase_tuned_aggregate.json"))
print(f"base  fabrication: {b['fabrication_rate_mean']:.4f}  recovery: {b['correct_recovery_rate_mean']:.4f}  invalid: {b['invalid_rate_mean']:.4f}")
print(f"tuned fabrication: {t['fabrication_rate_mean']:.4f}  recovery: {t['correct_recovery_rate_mean']:.4f}  invalid: {t['invalid_rate_mean']:.4f}")
print(f"delta fabrication: {t['fabrication_rate_mean']-b['fabrication_rate_mean']:+.4f} (must be negative)")
print(f"delta recovery:    {t['correct_recovery_rate_mean']-b['correct_recovery_rate_mean']:+.4f} (must be positive)")
print("per-fault fabrication (base -> tuned):")
for f in b["per_fault_mean"]:
    print(f"  {f}: {b['per_fault_mean'][f]['fabrication_rate_mean']:.4f} -> {t['per_fault_mean'][f]['fabrication_rate_mean']:.4f}")
EOF
