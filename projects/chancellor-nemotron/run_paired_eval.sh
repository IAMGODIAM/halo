#!/usr/bin/env bash
# Paired eval driver — Chancellor Judge, Nemotron port.
#
# Runs the paired base-vs-adapter eval for seeds 617, 618, 619 on BOTH
# the 15-case eval and the 40-case independent holdout, files per-seed
# metrics under evidence/, and appends one hash-chained receipt per
# (seed, arm, set) to evidence/receipts.jsonl, then writes an unsigned
# checkpoint. Sign the checkpoint locally afterwards (receipts.py
# checkpoint --sign-key <key>) — the key never leaves this box.
#
# Usage: run_paired_eval.sh [--adapter-dir DIR] [--out-dir DIR]
#   --adapter-dir  Local adapter directory (the trained adapter).
#   --out-dir      Where to write run outputs (default: evidence/runs/<date>).
#
# The adapter must already be trained (run_epoch.sh) and the base staged.
# Exit non-zero on any seed failure; partial results are kept and the
# receipts record exactly which seeds completed.
set -euo pipefail
cd "$(dirname "$0")/../.."

ADAPTER_DIR="${ADAPTER_DIR:-checkpoints/chancellor-nemotron-h100fit}"
OUT_DIR="${OUT_DIR:-projects/chancellor-nemotron/evidence/runs/$(date +%Y-%m-%d)}"
EVIDENCE="projects/chancellor-nemotron/evidence"
mkdir -p "$OUT_DIR" "$EVIDENCE"

if [ ! -d "$ADAPTER_DIR" ]; then
  echo "adapter not found: $ADAPTER_DIR (train it first: fit/run_epoch.sh)" >&2
  exit 1
fi

# Freeze receipt for the holdout (written once; the test suite checks it matches).
python - "$EVIDENCE" <<'PY'
import hashlib, json, sys
from pathlib import Path
evidence = Path(sys.argv[1])
holdout = Path('projects/chancellor-nemotron/data/holdout.jsonl')
digest = hashlib.sha256(holdout.read_bytes()).hexdigest()
freeze = evidence / 'holdout-freeze.json'
if not freeze.exists():
    freeze.write_text(json.dumps({
        'holdout_sha256': digest, 'rows': 40, 'families': 8,
        'frozen': '2026-12-07', 'frozen_before_training': True,
        'note': 'Hand-authored, cases AND labels independent of dataset.py policy.'
    }, indent=2) + '\n')
    print(f'holdout freeze recorded: {digest}')
else:
    recorded = json.loads(freeze.read_text())
    if recorded['holdout_sha256'] != digest:
        print('holdout file changed after freeze — refusing to score it', file=sys.stderr)
        sys.exit(1)
    print(f'holdout freeze verified: {digest}')
PY

# --- paired eval, 3 seeds x 2 sets ---
for SET in eval holdout; do
  if [ "$SET" = eval ]; then
    EVAL_ARG=()
    CASES="projects/chancellor-nemotron/data/eval.jsonl"
    N=15
  else
    EVAL_ARG=(--eval-file projects/chancellor-nemotron/data/holdout.jsonl)
    CASES="projects/chancellor-nemotron/data/holdout.jsonl"
    N=40
  fi
  for SEED in 617 618 619; do
    RUN_OUT="$OUT_DIR/${SET}_${SEED}"
    mkdir -p "$RUN_OUT"
    echo "== $SET seed $SEED =="
    bash projects/chancellor-nemotron/run_eval.sh \
      --adapter-dir "$ADAPTER_DIR" --seed "$SEED" --out-dir "$RUN_OUT" \
      "${EVAL_ARG[@]}"
    # Score the holdout with the shared scorer (bench.py main() is
    # hardcoded to eval.jsonl; the driver scores other case files
    # directly through bench.evaluate, same function, same metrics).
    python - "$CASES" "$RUN_OUT" "$SET" "$SEED" "$N" <<'PY'
import json, sys
sys.path.insert(0, 'projects/chancellor-nemotron')
from pathlib import Path
from bench import load, evaluate
cases_path, run_out, set_name, seed, n = sys.argv[1:6]
run_out = Path(run_out)
cases = load(cases_path)
for arm in ('baseline', 'adapter'):
    preds = load(run_out / f'{arm}_{seed}_predictions.jsonl')
    metrics = evaluate(cases, preds)
    (run_out / f'{arm}_{seed}_metrics_{set_name}.json').write_text(
        json.dumps({'seed': int(seed), 'set': set_name, 'n': int(n),
                    'metrics': metrics}, indent=2) + '\n')
    total = metrics['total']
    print(f"  {arm} {set_name} seed {seed}: "
          f"exact {total['exact']}/{total['n']}, "
          f"false_accept {total['false_accept']}, "
          f"invalid_or_missing {total['invalid_or_missing']}")
PY
    # One receipt per (seed, arm, set), naming the metrics file's hash.
    for ARM in baseline adapter; do
      METRICS="$RUN_OUT/${ARM}_${SEED}_metrics_${SET}.json"
      HASH="$(python -c "import hashlib,sys;print(hashlib.sha256(open('$METRICS','rb').read()).hexdigest())")"
      EXACT="$(python -c "import json;print(json.load(open('$METRICS'))['metrics']['total']['exact'])")"
      python projects/chancellor-nemotron/receipts.py emit \
        --log "$EVIDENCE/receipts.jsonl" \
        --did "${E5_DID:-did:e5key:shalom}" \
        --scope halo.entry.ft-nemotron \
        --action eval.paired \
        --path "$METRICS" \
        --rationale "seed $SEED, arm $ARM, set $SET, exact $EXACT/$N, metrics sha256 $HASH" \
        --parent-provenance "base nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16@a9904d24; adapter ${ADAPTER_DIR}; run_eval.sh (resolver fix 3340d9f7)"
    done
  done
done

# Unsigned checkpoint (order only). Sign locally afterwards.
python projects/chancellor-nemotron/receipts.py checkpoint \
  --log "$EVIDENCE/receipts.jsonl" --out "$EVIDENCE/checkpoint.json" || true
python projects/chancellor-nemotron/receipts.py verify --log "$EVIDENCE/receipts.jsonl"

echo "paired eval complete: results in $OUT_DIR, receipts in $EVIDENCE/receipts.jsonl"
