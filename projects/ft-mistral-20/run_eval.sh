#!/usr/bin/env bash
# ft-mistral-20 eval driver — REPAIRED staging copy (2026-12-12 red-team lane).
# Fixes vs filed copy: portable cwd (works from repo root, project dir, or
# anywhere), eval data resolved under data/, adapter staged pinned into
# .artifacts/ (never cwd), outputs to a fresh OUT_DIR (committed runs/
# evidence is never overwritten), base revision pinned, eval sha256
# preflight, exit codes propagate (set -euo pipefail; no masking echoes).
# Usage: bash projects/ft-mistral-20/run_eval.sh [base_model] [adapter_dir]
# Env: OUT_DIR, ADAPTER_DIR, BASE_REVISION, ADAPTER_REVISION, PYTHON_BIN,
#      DRY_RUN=1 (print commands, run nothing).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE="${1:-mistralai/Ministral-3-8B-Instruct-2512-BF16}"
BASE_REVISION="${BASE_REVISION:-fb3313d27dd71163eb24636a1845883489b542f2}"
ADAPTER="${2:-${ADAPTER_DIR:-}}"
ADAPTER_REVISION="${ADAPTER_REVISION:-d9edc03f352bffec629d6e30846a4e5fa5b6c520}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/runs-rerun}"
EVAL_FILE="$SCRIPT_DIR/data/eval.jsonl"
EVAL_SHA256="e3c840ebd590b563f6e20844c62cd53272908f1b41c8ed5123dbcfb770609689"

run() {
  if [ "${DRY_RUN:-0}" = "1" ]; then printf 'DRY_RUN:'; printf ' %q' "$@"; printf '\n';
  else "$@"; fi
}

# Preflight: fail before any GPU/download spend if inputs are wrong.
[ -f "$EVAL_FILE" ] || { echo "FATAL: eval file missing: $EVAL_FILE" >&2; exit 2; }
if command -v sha256sum >/dev/null 2>&1; then
  actual="$(sha256sum "$EVAL_FILE" | awk '{print $1}')"
  [ "$actual" = "$EVAL_SHA256" ] || { echo "FATAL: eval sha256 $actual != $EVAL_SHA256" >&2; exit 2; }
fi
if [ -e "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR" 2>/dev/null)" ] && [ "${DRY_RUN:-0}" != "1" ]; then
  echo "FATAL: OUT_DIR exists and is non-empty (refusing to overwrite evidence): $OUT_DIR" >&2
  echo "Set OUT_DIR to a fresh directory to rerun." >&2; exit 2
fi
run mkdir -p "$OUT_DIR"

# Artifact staging: pinned adapter into .artifacts/, never the caller's cwd.
if [ -z "$ADAPTER" ]; then
  if [ -d "$SCRIPT_DIR/adapter" ]; then
    ADAPTER="$SCRIPT_DIR/adapter"
  else
    ADAPTER="$SCRIPT_DIR/.artifacts/recon20-api-breaking-change-lora"
    run "$PYTHON_BIN" -c "from huggingface_hub import snapshot_download; snapshot_download('IAmGodIAm/recon20-api-breaking-change-lora', revision='$ADAPTER_REVISION', local_dir='$ADAPTER')"
  fi
fi

for SEED in 617 618 619; do
  for ARM in base tuned; do
    ADAPTER_ARGS=()
    [ "$ARM" = tuned ] && ADAPTER_ARGS=(--adapter "$ADAPTER")
    run "$PYTHON_BIN" "$SCRIPT_DIR/generate_predictions.py" --model "$BASE" \
      --revision "$BASE_REVISION" ${ADAPTER_ARGS[@]+"${ADAPTER_ARGS[@]}"} --seed "$SEED" \
      --temperature 0.2 --out "$OUT_DIR/${ARM}_seed${SEED}/predictions.jsonl"
    run "$PYTHON_BIN" "$SCRIPT_DIR/eval.py" \
      --predictions "$OUT_DIR/${ARM}_seed${SEED}/predictions.jsonl" \
      --arm "$ARM" --seed "$SEED" --out "$OUT_DIR/${ARM}_seed${SEED}/score.json"
    run "$PYTHON_BIN" "$SCRIPT_DIR/generate_predictions.py" --mode callsite \
      --model "$BASE" --revision "$BASE_REVISION" ${ADAPTER_ARGS[@]+"${ADAPTER_ARGS[@]}"} \
      --seed "$SEED" --out "$OUT_DIR/${ARM}_seed${SEED}/callsite.jsonl"
    run "$PYTHON_BIN" "$SCRIPT_DIR/eval.py" --mode callsite \
      --predictions "$OUT_DIR/${ARM}_seed${SEED}/callsite.jsonl" \
      --arm "$ARM" --seed "$SEED" --out "$OUT_DIR/${ARM}_seed${SEED}/callsite_score.json"
  done
done
run "$PYTHON_BIN" "$SCRIPT_DIR/eval.py" --aggregate \
  "$OUT_DIR/base_seed617/score.json" "$OUT_DIR/base_seed618/score.json" \
  "$OUT_DIR/base_seed619/score.json" --arm base --out "$OUT_DIR/base_aggregate.json"
run "$PYTHON_BIN" "$SCRIPT_DIR/eval.py" --aggregate \
  "$OUT_DIR/tuned_seed617/score.json" "$OUT_DIR/tuned_seed618/score.json" \
  "$OUT_DIR/tuned_seed619/score.json" --arm tuned --out "$OUT_DIR/tuned_aggregate.json"
echo "=== BASE vs TUNED (mean over seeds 617-619, N=300 per seed) ==="
OUT_DIR="$OUT_DIR" run "$PYTHON_BIN" - <<'EOF'
import json, os
out = os.environ["OUT_DIR"]
b = json.load(open(f"{out}/base_aggregate.json"))
t = json.load(open(f"{out}/tuned_aggregate.json"))
print(f"base  accuracy: {b['accuracy_mean']:.4f}  macro-F1: {b['macro_f1_mean']:.4f}  "
      f"breaking recall: {b['breaking_recall_mean']:.4f}")
print(f"tuned accuracy: {t['accuracy_mean']:.4f}  macro-F1: {t['macro_f1_mean']:.4f}  "
      f"breaking recall: {t['breaking_recall_mean']:.4f}")
print(f"delta accuracy: {t['accuracy_mean']-b['accuracy_mean']:+.4f}  "
      f"delta macro-F1: {t['macro_f1_mean']-b['macro_f1_mean']:+.4f}")
for arm in ("base", "tuned"):
    cs = [json.load(open(f"{out}/{arm}_seed{s}/callsite_score.json")) for s in (617, 618, 619)]
    print(f"{arm} call-site exact-match (N=39): {sum(c['exact_match_rate'] for c in cs)/3:.4f}")
EOF
