#!/usr/bin/env bash
# ft-inkling paired eval driver — REPAIRED staging copy (2026-12-12 red-team).
# Fixes vs filed copy: no box paths (/staged/base, checkpoints/..., staging/...
# removed); base+adapter staged from HF at pinned revisions into .artifacts/
# (or supplied via BASE_DIR/ADAPTER_DIR); bench/holdout resolved in-branch
# under data/; outputs to a fresh OUT_DIR (never repo-root runs/, never
# overwrites committed evidence; infer_inkling.py opens outputs with 'x');
# every cell is SCORED with bench.py and a summary.json is written (filed
# copy never scored); eval sha256 preflight; exit codes propagate.
# Usage: bash projects/ft-inkling-judge/run_eval.sh
# Env: BASE_DIR, ADAPTER_DIR, BASE_REVISION, ADAPTER_REVISION, OUT_DIR,
#      PYTHON_BIN, DRY_RUN=1.
# Adapter revision pinned to published head c3425e30a689bbaf20e84e2d15e9490a46172a83
# (full SHA from submission.yaml checkpoint record, 2026-12-12 execution lane).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_REVISION="${BASE_REVISION:-fcd43a4241eb71e9f56f5f4d4bb125438cc613d9}"
ADAPTER_REVISION="${ADAPTER_REVISION:-c3425e30a689bbaf20e84e2d15e9490a46172a83}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/runs-rerun}"
BENCH="$SCRIPT_DIR/data/eval.jsonl"
HOLDOUT="$SCRIPT_DIR/data/holdout.jsonl"

run() {
  if [ "${DRY_RUN:-0}" = "1" ]; then printf 'DRY_RUN:'; printf ' %q' "$@"; printf '\n';
  else "$@"; fi
}

# Preflight before any download/GPU time.
for pair in "$BENCH f6df6fc8e0ff0dec2cff2d7f73e955b71969cbd9429bf42f18976aa43fe10d10" \
            "$HOLDOUT 06ae4ca25b4ff1d4a43aa00ca77488b8b93ddd72f98af99e9a57cc7a0522ba18"; do
  set -- $pair
  [ -f "$1" ] || { echo "FATAL: cases file missing: $1" >&2; exit 2; }
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$1" | awk '{print $1}')"
    [ "$actual" = "$2" ] || { echo "FATAL: $1 sha256 $actual != $2" >&2; exit 2; }
  fi
done
if [ -e "$OUT_DIR" ] && [ -n "$(ls -A "$OUT_DIR" 2>/dev/null)" ] && [ "${DRY_RUN:-0}" != "1" ]; then
  echo "FATAL: OUT_DIR exists and is non-empty (refusing to overwrite): $OUT_DIR" >&2
  echo "Set OUT_DIR to a fresh directory to rerun." >&2; exit 2
fi
run mkdir -p "$OUT_DIR/scores"

# Artifact staging (infer_inkling.py is local_files_only, so local dirs are
# required; stage them pinned instead of assuming box mounts).
BASE="${BASE_DIR:-}"
if [ -z "$BASE" ]; then
  BASE="$SCRIPT_DIR/.artifacts/Inkling-2-Mini"
  run "$PYTHON_BIN" -c "from huggingface_hub import snapshot_download; snapshot_download('thinkingmachines/Inkling-2-Mini', revision='$BASE_REVISION', local_dir='$BASE')"
fi
ADAPTER="${ADAPTER_DIR:-}"
if [ -z "$ADAPTER" ]; then
  ADAPTER="$SCRIPT_DIR/.artifacts/inkling-2-mini-chancellor-judge"
  if [ -n "$ADAPTER_REVISION" ]; then
    run "$PYTHON_BIN" -c "from huggingface_hub import snapshot_download; snapshot_download('IAmGodIAm/inkling-2-mini-chancellor-judge', revision='$ADAPTER_REVISION', local_dir='$ADAPTER')"
  else
    echo "WARNING: ADAPTER_REVISION unset — adapter download is UNPINNED." >&2
    run "$PYTHON_BIN" -c "from huggingface_hub import snapshot_download; snapshot_download('IAmGodIAm/inkling-2-mini-chancellor-judge', local_dir='$ADAPTER')"
  fi
fi

for seed in 617 618 619; do
  for arm in base tuned; do
    ADAPTER_ARGS=()
    [ "$arm" = tuned ] && ADAPTER_ARGS=(--adapter-dir "$ADAPTER")
    for split in bench holdout; do
      cases="$BENCH"; [ "$split" = holdout ] && cases="$HOLDOUT"
      run "$PYTHON_BIN" "$SCRIPT_DIR/infer_inkling.py" --model-dir "$BASE" \
        ${ADAPTER_ARGS[@]+"${ADAPTER_ARGS[@]}"} --seed "$seed" \
        --cases "$cases" --out "$OUT_DIR/${arm}-${seed}-${split}.jsonl"
      if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "DRY_RUN: $PYTHON_BIN $SCRIPT_DIR/bench.py --cases $cases --predictions $OUT_DIR/${arm}-${seed}-${split}.jsonl > $OUT_DIR/scores/${arm}-${seed}-${split}.json"
      else
        "$PYTHON_BIN" "$SCRIPT_DIR/bench.py" --cases "$cases" \
          --predictions "$OUT_DIR/${arm}-${seed}-${split}.jsonl" \
          > "$OUT_DIR/scores/${arm}-${seed}-${split}.json"
      fi
    done
  done
done

if [ "${DRY_RUN:-0}" != "1" ]; then
  OUT_DIR="$OUT_DIR" "$PYTHON_BIN" - <<'EOF'
import json, os
out = os.environ["OUT_DIR"]
cells = {}
for arm in ("base", "tuned"):
    for seed in (617, 618, 619):
        for split in ("bench", "holdout"):
            d = json.load(open(f"{out}/scores/{arm}-{seed}-{split}.json"))
            m = d["metrics"]["total"]
            cells[f"{arm}-{seed}-{split}"] = {
                "exact": m["exact"], "n": m["n"],
                "invalid": m["invalid_or_missing"],
                "false_accept": m["false_accept"]}
means = {f"{arm}_{split}": sum(cells[f"{arm}-{s}-{split}"]["exact"]
         for s in (617, 618, 619)) / 3
         for arm in ("base", "tuned") for split in ("bench", "holdout")}
summary = {"cells": cells, "means": means, "bench_n": 15, "holdout_n": 40,
           "seeds": [617, 618, 619]}
json.dump(summary, open(f"{out}/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
EOF
fi
echo "EVAL DONE (scored; summary at $OUT_DIR/summary.json)"
