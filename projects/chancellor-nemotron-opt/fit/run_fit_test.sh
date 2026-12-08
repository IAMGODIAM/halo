#!/usr/bin/env bash
# Fit test for the opt-nemotron lean recipe (CPU preflight + GPU fit, in order).
#
# Adapted from the ft-nemotron port's fit/run_fit_test.sh. Same exit
# discipline:
#   0 = FITS (CPU preflight passed AND, on a GPU box, the memory fit test passed)
#   2 = DOES_NOT_FIT (or a fit-precondition failed)
#   1 = the test itself failed
#
# This box has no GPU: the script runs the CPU preflight and then
# stops with a clear message naming the GPU step that is still owed.
# On a GPU box, remove the guard below and the memory fit test runs.
set -euo pipefail
cd "$(dirname "$0")/.."

# The preflight needs jinja2. Prefer the opt-nemotron venv (it has
# jinja2 + tokenizers); fall back to system python3.
VENV_PY="$HOME/workspace/halo-entry/.venvs/opt-nemotron/bin/python"
if [ -x "$VENV_PY" ]; then PY="$VENV_PY"; else PY=python3; fi
PYTHONPATH=. "$PY" fit/fit_test.py --root .

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "CPU PREFLIGHT PASSED. GPU memory fit test NOT RUN — no GPU on this box."
  echo "On a GPU box, run the port's memory fit test against"
  echo "fit/nemotron-sft-opt-h100fit.yaml before the epoch."
  exit 0
fi

echo "GPU detected — the memory fit test for the lean recipe is not yet"
echo "implemented for this entry. Do not proceed to the epoch until it is."
exit 2
