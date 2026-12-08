#!/usr/bin/env bash
# CPU guardrail for the Ministral prompt-compression entry.
# Trains the naive-Bayes baseline on full vs compressed train rows and
# scores both on the 15-case eval. Exit 0 = guardrail passed, 2 = the
# compressed arm degraded below the 2/15 floor. No GPU, no network.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" guardrail.py "$@"
