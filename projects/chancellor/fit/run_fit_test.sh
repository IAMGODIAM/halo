#!/usr/bin/env bash
# Fit try sequence for the held H100 (80 GiB) — v2, corrected after Wabi's
# second-seat review (2026-12-06). Run from the SUBMISSION REPO ROOT (config
# data paths are repo-root relative).
#
# Exit-code discipline (the v1 bug Wabi caught): fit_test.py exits
#   0 = measured FITS · 2 = measured DOES NOT FIT (incl. explicit OOM) ·
#   1 = the run FAILED (no measurement exists).
# This script advances ONLY on an explicit 2. Any other nonzero — 1, 137,
# anything — stops the sequence as a failure. Nothing is masked.
#
# Sequence (Atlas's try order; free moves only):
#   PREFLIGHT  CPU render/tokenize of every row (fit_test.py --preflight)
#   STEP 1     batch 1 + accumulation 16 + gradient checkpointing, adamw_torch
#   STEP 2     step 1 + adamw_bnb_8bit   (only on step 1's explicit 2)
#   STEP 3     max_length 512 — MANUAL ONLY, and only if the preflight's
#              rows_over_512 is a verified 0. This script never runs it;
#              it prints the count and stops.
# Past the stop line (needs a fresh team freeze decision): rank cuts, QLoRA.
set -u
cd "$(dirname "$0")"
FIT_DIR="$PWD"
REPO_ROOT="$(cd ../../.. && pwd)"
cd "$REPO_ROOT"
DATA="$REPO_ROOT/projects/chancellor/data/train.jsonl"

echo "=== PREFLIGHT (CPU, all rows) ==="
python "$FIT_DIR/fit_test.py" --config "$FIT_DIR/glimmer-sft-h100fit.yaml" \
    --data "$DATA" --preflight
rc=$?
[ $rc -ne 0 ] && { echo "FIT VERDICT: PREFLIGHT FAILED (rc=$rc) — no GPU time consumed. STOP."; exit 1; }

run_step () {
  local name="$1" cfg="$2"
  echo "=== FIT $name : $cfg ==="
  python "$FIT_DIR/fit_test.py" --config "$FIT_DIR/$cfg" --data "$DATA"
  return $?
}

run_step STEP1 glimmer-sft-h100fit.yaml
rc=$?
[ $rc -eq 0 ] && { echo "FIT VERDICT: STEP1 FITS"; exit 0; }
[ $rc -ne 2 ] && { echo "FIT VERDICT: STEP1 RUN FAILED (rc=$rc, no measurement) — STOP."; exit 1; }

run_step STEP2 glimmer-sft-h100fit-8bit.yaml
rc=$?
[ $rc -eq 0 ] && { echo "FIT VERDICT: STEP2 FITS"; exit 0; }
[ $rc -ne 2 ] && { echo "FIT VERDICT: STEP2 RUN FAILED (rc=$rc, no measurement) — STOP."; exit 1; }

echo "FIT VERDICT: STEPS 1-2 MEASURED DOES_NOT_FIT at max_length 1024."
echo "Step 3 (max_length 512) is MANUAL and gated on the PREFLIGHT line above:"
echo "it may be considered only if rows_over_512=0 was printed there. If any"
echo "row exceeds 512 tokens, step 3 truncates training data — STOP AND REPORT."
exit 2
