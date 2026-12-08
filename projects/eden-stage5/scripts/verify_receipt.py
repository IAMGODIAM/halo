"""verify_receipt.py -- the receipt-verification CLI (Stage 2).

The record's named verifier surface (RECORD §3.5: ``replay.py`` /
``verify_receipt.py``). This is NOT a second implementation: it is a
thin alias over ``replay.py verify`` -- the same verification path,
the same five checks (trajectory, chain, grade, genesis, end_state),
the same exit contract (0 iff every check passes). One code path, two
entry names, so the surface cannot drift into two verifiers that
disagree.

Usage:
  python3 scripts/verify_receipt.py --receipt <receipt.json> \
      --records <turn_records.jsonl> --config <task-teaching-v1.yaml>

(The ``verify`` subcommand of replay.py is implied: this CLI takes the
receipt arguments directly. ``verify_receipt.py verify ...`` also
works -- the subcommand is passed through when given.)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from replay import main  # noqa: E402

if __name__ == "__main__":
    argv = sys.argv[1:]
    if not argv or argv[0] != "verify":
        # Imply replay.py's ``verify`` subcommand (same path, same checks).
        sys.argv = [sys.argv[0], "verify"] + argv
    raise SystemExit(main())
