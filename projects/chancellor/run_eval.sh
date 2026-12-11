#!/usr/bin/env bash
# Paired base-vs-adapter evaluation for the Chancellor Protocol Judge.
# Runs on the competition image on a GPU node. Call it through bash (bash run_eval.sh).
#
# Where the base model and the adapter come from, first match wins:
#   1. explicit:  --base-dir DIR / --adapter-dir DIR, or BASE_DIR / ADAPTER_DIR (must be valid, else fail)
#   2. staged:    $STAGED_ROOT/base and $STAGED_ROOT/adapter (STAGED_ROOT defaults to /staged)
#   3. HF cache:  the pinned revisions below, already in the local HuggingFace cache (HF_HOME)
#   4. download:  the same pinned public revisions from HuggingFace (no token needed)
# Nothing matched: stop with a message naming every place tried.
#   BASE_REPO/BASE_REVISION       default: model_name_or_path/model_revision of glimmer-sft.yaml
#   ADAPTER_REPO/ADAPTER_REVISION default: the published adapter at its measured revision
#   OUT_DIR  where predictions/metrics go (default: a fresh directory under ${TMPDIR:-/tmp}, outside the repo)
#   --resolve-only (or CHANCELLOR_EVAL_RESOLVE_ONLY=1): print the resolved paths and exit; downloads nothing.
set -euo pipefail
cd "$(dirname "$0")/../.."

usage() { sed -n '2,17p' "$0" >&2; exit 2; }
RESOLVE_ONLY="${CHANCELLOR_EVAL_RESOLVE_ONLY:-0}"
while [ $# -gt 0 ]; do
  case "$1" in
    --base-dir) BASE_DIR="${2:?--base-dir needs a value}"; shift 2 ;;
    --adapter-dir) ADAPTER_DIR="${2:?--adapter-dir needs a value}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?--out-dir needs a value}"; shift 2 ;;
    --resolve-only) RESOLVE_ONLY=1; shift ;;
    -h|--help) usage ;;
    *) echo "run_eval.sh: unknown argument: $1" >&2; usage ;;
  esac
done

CONFIG=projects/chancellor/glimmer-sft.yaml
yaml_value() { sed -n "s/^$1:[[:space:]]*\([^[:space:]#]*\).*/\1/p" "$CONFIG" | head -n 1; }
BASE_REPO="${BASE_REPO:-$(yaml_value model_name_or_path)}"
BASE_REVISION="${BASE_REVISION:-$(yaml_value model_revision)}"
ADAPTER_REPO="${ADAPTER_REPO:-IAmGodIAm/chancellor-judge-glimmer-lora}"
ADAPTER_REVISION="${ADAPTER_REVISION:-3d3046adbe9556c4eab5c12b9b80e07c9621e602}"
STAGED_ROOT="${STAGED_ROOT:-/staged}"

die() { echo "run_eval.sh: $*" >&2; exit 1; }
valid_base() {
  [ -d "$1" ] && [ -s "$1/config.json" ] && [ -s "$1/tokenizer.json" ] &&
    [ -s "$1/tokenizer_config.json" ] || return 1
  if [ ! -e "$1/model.safetensors.index.json" ]; then
    [ -s "$1/model.safetensors" ]; return
  fi
  python - "$1" <<'PYINDEX'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
try:
    shards = set(json.loads((root / "model.safetensors.index.json").read_text())["weight_map"].values())
    valid = bool(shards) and all((root / name).is_file() and (root / name).stat().st_size for name in shards)
except (OSError, ValueError, KeyError, TypeError):
    valid = False
sys.exit(0 if valid else 1)
PYINDEX
}
valid_adapter() {  # the same check infer.py makes before loading
  [ -d "$1" ] && [ -s "$1/adapter_config.json" ] &&
    { [ -s "$1/adapter_model.safetensors" ] || [ -s "$1/adapter_model.bin" ]; }
}
hf_snapshot() {  # $1 repo, $2 revision, $3 1=cache only; prints the local snapshot directory
  HF_REPO="$1" HF_REV="$2" HF_LOCAL="$3" python - <<'PY'
import os
from huggingface_hub import snapshot_download
print(snapshot_download(os.environ['HF_REPO'], revision=os.environ['HF_REV'],
                        local_files_only=os.environ['HF_LOCAL'] == '1', token=False))
PY
}

# $1 kind (base|adapter), $2 explicit value, $3 repo, $4 revision. Sets RESOLVED and SOURCE.
resolve() {
  local kind="$1" explicit="$2" repo="$3" rev="$4" check="valid_$1" tried path
  if [ -n "$explicit" ]; then
    "$check" "$explicit" || die "$kind: explicit path '$explicit' is not a valid $kind directory (fail closed; not falling back)"
    RESOLVED="$explicit"; SOURCE=explicit; return
  fi
  tried="$STAGED_ROOT/$kind"
  if "$check" "$STAGED_ROOT/$kind"; then RESOLVED="$STAGED_ROOT/$kind"; SOURCE=staged; return; fi
  [ -n "$repo" ] && [ -n "$rev" ] || die "$kind: no HuggingFace repo/revision to fall back to (tried: $tried)"
  tried="$tried, HF cache $repo@$rev"
  if path="$(hf_snapshot "$repo" "$rev" 1 2>/dev/null)" && "$check" "$path"; then
    RESOLVED="$path"; SOURCE=hf-cache; return
  fi
  if [ "$RESOLVE_ONLY" = 1 ]; then RESOLVED="(would download $repo@$rev)"; SOURCE=hf-download; return; fi
  tried="$tried, HF download $repo@$rev"
  echo "run_eval.sh: $kind: downloading $repo@$rev from HuggingFace" >&2
  if path="$(hf_snapshot "$repo" "$rev" 0)" && "$check" "$path"; then
    RESOLVED="$path"; SOURCE=hf-download; return
  fi
  die "$kind: no valid $kind found (tried: $tried). Set ${kind^^}_DIR or pass --$kind-dir."
}

resolve base "${BASE_DIR:-}" "$BASE_REPO" "$BASE_REVISION"; BASE_DIR="$RESOLVED"; BASE_SOURCE="$SOURCE"
resolve adapter "${ADAPTER_DIR:-}" "$ADAPTER_REPO" "$ADAPTER_REVISION"; ADAPTER_DIR="$RESOLVED"; ADAPTER_SOURCE="$SOURCE"
OUT_DIR="${OUT_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/chancellor-eval.XXXXXX")}"
echo "run_eval.sh: base=$BASE_DIR [$BASE_SOURCE] adapter=$ADAPTER_DIR [$ADAPTER_SOURCE] out=$OUT_DIR" >&2
[ "$RESOLVE_ONLY" = 1 ] && exit 0

mkdir -p "$OUT_DIR"
for seed in 617 618 619; do
  python projects/chancellor/infer.py --model-dir "$BASE_DIR" --seed "$seed" --out "$OUT_DIR/base-$seed.jsonl"
  python projects/chancellor/infer.py --model-dir "$BASE_DIR" --adapter-dir "$ADAPTER_DIR" --seed "$seed" --out "$OUT_DIR/tuned-$seed.jsonl"
  for arm in base tuned; do
    python projects/chancellor/bench.py --predictions "$OUT_DIR/$arm-$seed.jsonl" > "$OUT_DIR/$arm-$seed-metrics.json"
  done
done
