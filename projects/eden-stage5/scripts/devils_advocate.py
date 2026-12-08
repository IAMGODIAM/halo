"""devils_advocate.py -- Devil's Advocate CLI (Stage 2).

Reads a claim JSON (the shape advocate_check takes: claim_id,
statement, policy_id, train_seeds, eval_seeds, train_mean,
eval_mean, gap, determinism) and a policy source path, runs the
four mechanical checks, and writes the verdict JSON. The verdict
travels with the claim; a claim with any objection is not filed as
a finding.

Usage:
  python3 scripts/devils_advocate.py --claim /tmp/claim.json \
      --policy-source eden_rl/policies.py --out /tmp/da-verdict.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

BUILD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUILD_ROOT)

from eden_rl.devils_advocate import advocate_check  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="eden-rl Devil's Advocate check")
    parser.add_argument("--claim", required=True, help="claim JSON file")
    parser.add_argument("--policy-source", default=None,
                        help="policy source file (default: eden_rl/policies.py)")
    parser.add_argument("--out", required=True, help="verdict JSON file")
    args = parser.parse_args()

    with open(args.claim, "r", encoding="utf-8") as handle:
        claim = json.load(handle)
    source = args.policy_source or os.path.join(BUILD_ROOT, "eden_rl", "policies.py")
    verdict = advocate_check(claim, policy_source_path=source)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(verdict, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
