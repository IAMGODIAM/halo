#!/usr/bin/env bash
# WeedID eval re-run — base + 3 tuned seeds (617/618/619), v3 harness.
# Clean-checkout driver: resolves the repo root from this script's location,
# fetches pinned base/adapter/eval artifacts from Hugging Face, verifies
# SHA256s, then runs the harness sequentially. Any failure aborts with a
# nonzero exit (set -euo pipefail); failures are never masked.
#
# Run from anywhere:  bash projects/weedid/weedid-eval-run.sh
# Needs: 1 GPU and the competition image Python env (torch, transformers,
# peft, pyarrow, Pillow, huggingface_hub). GPU selection: CUDA_VISIBLE_DEVICES
# if set, else GPU (default 0) — no box-local paths, no fixed device index.
# Offline/staged overrides: WEEDID_BASE_DIR, WEEDID_ADAPTER_DIR,
# WEEDID_EVAL_FILE, WEEDID_WORK (default <repo>/projects/weedid/.eval-work).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
WORK="${WEEDID_WORK:-$REPO_ROOT/projects/weedid/.eval-work}"
SCORES="$WORK/scores"
mkdir -p "$SCORES"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${GPU:-0}}"

# Pinned artifacts (revisions recorded in competition/submission.yaml).
BASE_REPO="google/gemma-3-4b-it"
BASE_REV="093f9f388b31de276ce2de164bdc2081324b9767"
ADAPTER_REPO="IAmGodIAm/weedid-gemma-3-4b-lora"
ADAPTER_REV="60e187ccb9a5c2d1eb3a05091ef740b877981cad"
DATASET_REPO="IAmGodIAm/weedid-sft"
DATASET_REV="bc582c95e1a606d5b1170107f10d9adc7fe1db33"
EVAL_SHA256="ce6903c4a3a0e289008161a8e2aa2f3d26bea8a0876c4abad98eae6163e78d4d"

BASE_DIR="${WEEDID_BASE_DIR:-}"
ADAPTER_DIR="${WEEDID_ADAPTER_DIR:-}"
EVAL_FILE="${WEEDID_EVAL_FILE:-}"

if [ -z "$BASE_DIR" ] || [ -z "$ADAPTER_DIR" ] || [ -z "$EVAL_FILE" ]; then
  # Fetch only what is not staged; print resolved paths for the shell.
  eval "$(WORK="$WORK" BASE_REPO="$BASE_REPO" BASE_REV="$BASE_REV" \
    ADAPTER_REPO="$ADAPTER_REPO" ADAPTER_REV="$ADAPTER_REV" \
    DATASET_REPO="$DATASET_REPO" DATASET_REV="$DATASET_REV" \
    BASE_DIR="$BASE_DIR" ADAPTER_DIR="$ADAPTER_DIR" EVAL_FILE="$EVAL_FILE" \
    python3 - <<'PY'
import os, shlex
from huggingface_hub import hf_hub_download, snapshot_download
work = os.environ["WORK"]
base = os.environ["BASE_DIR"] or snapshot_download(
    os.environ["BASE_REPO"], revision=os.environ["BASE_REV"],
    local_dir=os.path.join(work, "base"))
adapter = os.environ["ADAPTER_DIR"] or snapshot_download(
    os.environ["ADAPTER_REPO"], revision=os.environ["ADAPTER_REV"],
    local_dir=os.path.join(work, "adapters"))
eval_file = os.environ["EVAL_FILE"] or hf_hub_download(
    os.environ["DATASET_REPO"], "eval.parquet", repo_type="dataset",
    revision=os.environ["DATASET_REV"], local_dir=work)
for name, value in [("BASE_DIR", base), ("ADAPTER_DIR", adapter),
                    ("EVAL_FILE", eval_file)]:
    print(f"{name}={shlex.quote(value)}")
PY
  )"
fi

# Verify the frozen eval split and the three checkpoint-832 adapters.
echo "$EVAL_SHA256  $EVAL_FILE" | sha256sum -c -
echo "0fc4d61b616a22268af96321435f852285559f6c45335c8ed56ee17dd5b624cc  $ADAPTER_DIR/seed617/adapter_model.safetensors" | sha256sum -c -
echo "026e2c825c00c575bff3f6ef26d8e4415abae67e0ae6b50c35d0ea4cb07ab45c  $ADAPTER_DIR/seed618/adapter_model.safetensors" | sha256sum -c -
echo "3577ffd3a8f5c9efad75a915d3dd861906145d1f7661692de300a9cf241ea928  $ADAPTER_DIR/seed619/adapter_model.safetensors" | sha256sum -c -

run_eval() {
  local name="$1"; shift
  echo "=== $name start $(date -u +%FT%TZ) ===" | tee -a "$SCORES/run-all.log"
  python3 "$SCRIPT_DIR/eval_weedid_v3.py" --eval "$EVAL_FILE" \
    --model "$BASE_DIR" "$@" --out "$SCORES/score-$name.json" \
    2>&1 | tee "$SCORES/$name.log"
  echo "=== $name exit 0 $(date -u +%FT%TZ) ===" | tee -a "$SCORES/run-all.log"
}

run_eval base
run_eval tuned-617 --adapter "$ADAPTER_DIR/seed617"
run_eval tuned-618 --adapter "$ADAPTER_DIR/seed618"
run_eval tuned-619 --adapter "$ADAPTER_DIR/seed619"
echo "=== ALL DONE $(date -u +%FT%TZ) ===" | tee -a "$SCORES/run-all.log"
