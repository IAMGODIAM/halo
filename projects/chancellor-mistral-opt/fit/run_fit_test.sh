#!/usr/bin/env bash
# Fit test for the Ministral opt recipe — CPU checks only.
# Exit 0 = the opt recipe passes its preflight, 2 = DOES_NOT_FIT,
# 1 = the test itself failed. No GPU, no network.
# Uses $PYTHON when set, else the build venv (which carries jinja2,
# tokenizers, pyyaml), else python3.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$HOME/workspace/halo-entry/.venvs/opt-mistral/bin/python" ]; then
  PY="$HOME/workspace/halo-entry/.venvs/opt-mistral/bin/python"
else
  PY=python3
fi
"$PY" fit/fit_test.py "$@"
