#!/usr/bin/env bash
# CPU guardrail: naive-Bayes baseline, same scorer as the ft-nemotron
# port, on FULL vs COMPRESSED prompts (opt-nemotron entry).
#
# Both arms use --full-content, so the baseline featurises the full
# user content (prompt + case) and the compression is genuinely
# exercised — the port's case-only baseline would be vacuous here
# (the prompt never entered the features). See bench.py.
#
# Guardrail (evidence/frozen-metric.md): exact-match on the 15-case
# eval must not degrade below 2/15 on EITHER arm. 2/15 is the port's
# recorded case-only baseline — the floor, not a target. If the
# compressed arm scores below 2/15, the compression is rejected.
#
# Outputs: evidence/guardrail-full.json, evidence/guardrail-compressed.json.
# Exit 0 = guardrail passed on both arms; 1 = guardrail failed.
set -euo pipefail
cd "$(dirname "$0")"

python3 bench.py --full-content \
  --out evidence/guardrail-full.json > /tmp/guardrail-full.stdout
python3 bench.py --compressed --full-content \
  --train-file data/train-compressed.jsonl \
  --out evidence/guardrail-compressed.json > /tmp/guardrail-compressed.stdout

python3 - <<'PY'
import json, sys
full = json.load(open('evidence/guardrail-full.json'))
comp = json.load(open('evidence/guardrail-compressed.json'))
f = full['metrics']['total']['exact']
c = comp['metrics']['total']['exact']
print(f"guardrail: full exact {f}/15, compressed exact {c}/15 (floor 2/15)")
if f < 2 or c < 2:
    print("GUARDRAIL FAILED: an arm scored below 2/15 — compression rejected", file=sys.stderr)
    sys.exit(1)
print("GUARDRAIL PASSED: neither arm degraded below 2/15")
PY
