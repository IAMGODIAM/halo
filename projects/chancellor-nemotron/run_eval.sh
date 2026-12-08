#!/usr/bin/env bash
# Chancellor Judge, Nemotron port — paired base vs adapter eval.
#
# Port of the ft-meta Chancellor run_eval.sh (Sarah, IAMGODIAM/halo
# projects/chancellor/run_eval.sh, as patched by commit 3340d9f7 —
# Wabi's rerun resolver fix, applied verbatim here). The resolver
# logic (valid_base / valid_adapter / hf_snapshot) is carried over
# unchanged: complete weight/tokenizer checks + token=False.
#
# Usage: run_eval.sh [--adapter-dir DIR] [--eval-file FILE] [--seed N] [--out-dir DIR]
#   --adapter-dir  Local adapter directory (used for the paired run on
#                  the training box; the judges' rerun uses the Hub repo).
#   --eval-file    Eval file to score (default: data/eval.jsonl; pass
#                  the independent holdout file to score it).
#   --seed         Which seed to run (default: 617).
#   --out-dir      Where to write the results (default: a mktemp dir).
#
# Output: the same six result files the Glimmer entry produces,
# prefixed with the seed (baseline_<seed> / adapter_<seed>):
#   <prefix>_predictions.jsonl, <prefix>_raw.jsonl, <prefix>_metrics.json
# The paired eval driver runs this script 3 times per arm (seeds 617,
# 618, 619) and files per-seed metrics + hash-chained receipts under
# projects/chancellor-nemotron/evidence/.
set -euo pipefail

CONFIG="projects/chancellor-nemotron/nemotron-sft.yaml"
INFER="projects/chancellor-nemotron/infer.py"
BENCH="projects/chancellor-nemotron/bench.py"
ADAPTER_REPO="${ADAPTER_REPO:-IAmGodIAm/chancellor-judge-nemotron-lora}"
ADAPTER_REVISION="${ADAPTER_REVISION:-}"
BASE_REPO="${BASE_REPO:-}"
BASE_REVISION="${BASE_REVISION:-}"
ADAPTER_DIR=""
EVAL_FILE=""
SEED="617"
OUT_DIR="$(mktemp -d chancellor-nemotron-eval.XXXXXX)"

while [ $# -gt 0 ]; do
  case "$1" in
    --adapter-dir) ADAPTER_DIR="$2"; shift 2 ;;
    --eval-file) EVAL_FILE="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done
export PYTHONUNBUFFERED=1
mkdir -p "$OUT_DIR"

# --- resolver (Wabi's rerun fix, carried over verbatim) ---

# valid_base DIR — a staged base is valid only if it holds the complete
# weight set (14 shards + index) AND the tokenizer AND the config.
# A directory holding only config.json is NOT a valid base and must
# fail closed. (This was the live rerun hole: the old check looked at
# config.json only, and a fixture base holding only config.json was
# selected as [staged], exit 0.)
valid_base() {
  local d="$1"
  [ -d "$d" ] || return 1
  [ -f "$d/config.json" ] || return 1
  [ -f "$d/model.safetensors.index.json" ] || return 1
  [ -f "$d/tokenizer.json" ] || return 1
  [ -f "$d/tokenizer_config.json" ] || return 1
  # All 14 shards named in the index must be present.
  python - "$d" <<'PY' || return 1
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
idx = json.loads((d / 'model.safetensors.index.json').read_text())
shards = sorted(set(idx['weight_map'].values()))
missing = [s for s in shards if not (d / s).is_file()]
if missing:
    print(f'missing shards: {missing}', file=sys.stderr)
    sys.exit(1)
PY
  return 0
}

# valid_adapter DIR — an adapter is valid only if it holds the config
# AND a weight file.
valid_adapter() {
  local d="$1"
  [ -d "$d" ] || return 1
  [ -f "$d/adapter_config.json" ] || return 1
  { [ -f "$d/adapter_model.safetensors" ] || [ -f "$d/adapter_model.bin" ]; } || return 1
  return 0
}

# hf_snapshot REPO REVISION KIND DEST — download the full repo with
# token=False (public repos need no auth; an explicit token=False keeps
# the rerun from hanging on a credential prompt). Prints the snapshot
# directory the Hub call returns (== DEST on a real download) to
# stdout, so callers validate the path that was actually staged.
hf_snapshot() {
  python - "$1" "$2" "$3" "$4" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, revision, kind, dest = sys.argv[1:5]
print(snapshot_download(repo_id=repo, revision=revision, local_dir=dest, token=False))
PY
}

# resolve KIND REPO REVISION STAGED_DIR — prefer a valid staged dir;
# fall back to the Hub (with the pinned revision); fail closed if
# neither yields a complete artifact. Prints ONLY the resolved path
# to stdout (this function is used in command substitution); status
# goes to stderr.
resolve() {
  local kind="$1" repo="$2" revision="$3" staged="$4"
  if [ -n "$staged" ]; then
    if [ -d "$staged" ]; then
      if [ "$kind" = base ]; then
        valid_base "$staged" && { echo "$staged"; return 0; }
      else
        valid_adapter "$staged" && { echo "$staged"; return 0; }
      fi
      echo "$kind: staged dir $staged exists but is incomplete" >&2
      return 1
    fi
    # Staged path named but absent: download there.
    if [ -z "$repo" ] || [ -z "$revision" ]; then
      echo "$kind: no staged $kind at $staged and no HuggingFace repo/revision to fall back to" >&2
      return 1
    fi
    local downloaded
    downloaded="$(hf_snapshot "$repo" "$revision" "$kind" "$staged")" || return 1
    if [ "$kind" = base ]; then
      valid_base "$downloaded" || { echo "$kind: downloaded $kind is incomplete" >&2; return 1; }
    else
      valid_adapter "$downloaded" || { echo "$kind: downloaded $kind is incomplete" >&2; return 1; }
    fi
    echo "$downloaded"
    return 0
  fi
  # No staged path named: Hub into the canonical checkpoints dir.
  if [ -z "$repo" ] || [ -z "$revision" ]; then
    echo "$kind: no HuggingFace repo/revision to fall back to" >&2
    return 1
  fi
  local dest="checkpoints/chancellor-nemotron-$kind"
  local downloaded
  downloaded="$(hf_snapshot "$repo" "$revision" "$kind" "$dest")" || return 1
  if [ "$kind" = base ]; then
    valid_base "$downloaded" || { echo "$kind: downloaded $kind is incomplete" >&2; return 1; }
  else
    valid_adapter "$downloaded" || { echo "$kind: downloaded $kind is incomplete" >&2; return 1; }
  fi
  echo "$downloaded"
}

# --- config pins (the recipe is the source of truth for the base) ---
if [ -z "$BASE_REPO" ] || [ -z "$BASE_REVISION" ]; then
  BASE_REPO="$(python -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['model_name_or_path'])")"
  BASE_REVISION="$(python -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['model_revision'])")"
fi

# --- stage the base (prefer a local staged dir, else the Hub) ---
BASE_DIR="$(resolve base "$BASE_REPO" "$BASE_REVISION" \
  "${BASE_DIR:-checkpoints/chancellor-judge-nemotron-base}")" || exit 1

# --- stage the adapter (local dir if given, else the Hub repo) ---
if [ -n "$ADAPTER_DIR" ]; then
  ADAPTER_PATH="$ADAPTER_DIR"
  valid_adapter "$ADAPTER_PATH" || { echo "adapter: $ADAPTER_DIR is not a complete adapter" >&2; exit 1; }
  echo "[adapter] local: $ADAPTER_PATH"
else
  ADAPTER_PATH="$(resolve adapter "$ADAPTER_REPO" "$ADAPTER_REVISION" "")" || exit 1
fi

# --- paired run, one seed ---
EVAL_ARG=()
if [ -n "$EVAL_FILE" ]; then
  EVAL_ARG=(--eval-file "$EVAL_FILE")
fi
python "$INFER" --model-dir "$BASE_DIR" --seed "$SEED" \
  --out "$OUT_DIR/baseline_${SEED}_predictions.jsonl" "${EVAL_ARG[@]}"
python "$INFER" --model-dir "$BASE_DIR" --adapter-dir "$ADAPTER_PATH" --seed "$SEED" \
  --out "$OUT_DIR/adapter_${SEED}_predictions.jsonl" "${EVAL_ARG[@]}"

# bench.py's main() is hardcoded to data/eval.jsonl (the shared scorer is
# reused verbatim). When a different eval file is given, skip bench here —
# the paired-eval driver scores that set directly through bench.evaluate.
if [ -z "$EVAL_FILE" ]; then
  python "$BENCH" "$OUT_DIR/baseline_${SEED}_predictions.jsonl" \
    --out "$OUT_DIR/baseline_${SEED}_metrics.json"
  python "$BENCH" "$OUT_DIR/adapter_${SEED}_predictions.jsonl" \
    --out "$OUT_DIR/adapter_${SEED}_metrics.json"
  echo "results in $OUT_DIR"
  cat "$OUT_DIR/baseline_${SEED}_metrics.json"
  cat "$OUT_DIR/adapter_${SEED}_metrics.json"
else
  echo "predictions in $OUT_DIR (scored by the paired-eval driver)"
fi
