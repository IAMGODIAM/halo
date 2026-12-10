#!/usr/bin/env python3
"""Build the converted SFT file for #19 LogSqueezer (retrain, 2026-12-09).

Rebuilds data/logsqueezer-train-sft-v1.jsonl from the FROZEN data/train.jsonl
(300 rows, never modified) + the pinned instruction paragraph from
generate_dataset.PROMPT (377 chars, identical on all rows).

Row format: {"prompt": [{"role": "system", ...}, {"role": "user", ...},
{"role": "assistant", ...}]} where:
  system    = pinned instruction paragraph (PROMPT before "\\n\\nRAW OUTPUT:")
  user      = "RAW OUTPUT:\\n" + row["raw_output"]
  assistant = row["output"] verbatim (starts "COMPRESSED:\\n...")

Verification gate (Dec 8 record, staging record §1a.1): the output file's
SHA256 MUST be 0611578fcad9cb831cc9204b72befd87dbfedeec422ec5f9f72d6e62ccc5e2e1
(300 rows). Verified byte-identical by the parent lane on 2026-12-09 with
json.dumps default separators. If the hash does not match, STOP — do not fire.

Usage:
  python3 build_sft_rows.py --train data/train.jsonl \
      --out data/logsqueezer-train-sft-v1.jsonl
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_dataset import PROMPT  # noqa: E402

EXPECTED_SHA256 = "0611578fcad9cb831cc9204b72befd87dbfedeec422ec5f9f72d6e62ccc5e2e1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(HERE / "data" / "train.jsonl"))
    ap.add_argument("--out", default=str(HERE / "data" / "logsqueezer-train-sft-v1.jsonl"))
    a = ap.parse_args()
    system = PROMPT.split("\n\nRAW OUTPUT:")[0]
    assert len(system) == 377, f"pinned system paragraph is {len(system)} chars, expected 377"
    rows = [json.loads(line) for line in Path(a.train).read_text().splitlines() if line.strip()]
    assert len(rows) == 300, f"train rows {len(rows)}, expected 300"
    out = []
    for r in rows:
        assert set(r.keys()) >= {"raw_output", "output"}, f"row missing fields: {sorted(r.keys())}"
        out.append({"prompt": [
            {"role": "system", "content": system},
            {"role": "user", "content": "RAW OUTPUT:\n" + r["raw_output"]},
            {"role": "assistant", "content": r["output"]},
        ]})
    for row in out:
        assert [m["role"] for m in row["prompt"]] == ["system", "user", "assistant"]
    dest = Path(a.out)
    with open(dest, "w") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(f"rows: {len(out)}")
    print(f"sha256: {sha}")
    print(f"expected: {EXPECTED_SHA256}")
    if sha != EXPECTED_SHA256:
        print("FATAL: converted SFT hash mismatch — do not fire", file=sys.stderr)
        return 1
    print("MATCH — converted SFT file verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
