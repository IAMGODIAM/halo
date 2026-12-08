#!/usr/bin/env python3
"""Recon #17 — build the REWORK SFT train file (one targeted rework round).

Intervention (PM-authorized, following the #15 rework precedent of
upweighting by duplication): the tuned model over-calls OMISSION on gold
MATCH rows (false-alarm 50.83% vs bar <=10%; MATCH accuracy 49.17%).
MATCH rows are 160/400 of train yet the model still hallucinates omissions
in faithful reports — a decision-threshold/bias issue, not data volume.
The rework rebalances the mix toward MATCH discrimination: each MATCH row
appears 3x (original + 2 extra copies); OMISSION and FABRICATION rows
appear once. New mix: 720 rows = MATCH 480 / OMISSION 120 / FABRICATION
120. Deterministic shuffle, seed 617. No new data, no generator change.
Train file only — never eval. Frozen metric, base model, eval unchanged.
The epoch change (1 -> 2) is in the rework config, not here.
"""
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

LANE = Path("/home/ubuntu/sra17-self-report-auditor")
ASSIST_RE = re.compile(r"^VERDICT: (MATCH|OMISSION|FABRICATION)\nEVIDENCE: .+$")


def verdict(prompt):
    for m in prompt:
        if m.get("role") in ("model", "assistant"):
            mm = re.search(r"VERDICT:\s*(MATCH|OMISSION|FABRICATION)", m.get("content", ""))
            return mm.group(1) if mm else "?"
    return "?"


def main():
    rows = [json.loads(l) for l in open(LANE / "data" / "sra-train-sft-v1.jsonl") if l.strip()]
    assert len(rows) == 400, len(rows)
    assert Counter(verdict(r["prompt"]) for r in rows) == {"MATCH": 160, "OMISSION": 120, "FABRICATION": 120}, Counter(verdict(r["prompt"]) for r in rows)
    prompts = [json.loads(l) for l in open(LANE / "prompts" / "prompts.jsonl") if l.strip()]
    pinned = prompts[0]["system"]
    for r in rows:
        assert r["prompt"][0]["role"] == "system" and r["prompt"][0]["content"] == pinned, "system prompt mismatch"
        assert ASSIST_RE.match(r["prompt"][-1]["content"]), "assistant span malformed"
    out = []
    for r in rows:
        copies = 3 if verdict(r["prompt"]) == "MATCH" else 1
        out.extend([r] * copies)
    assert len(out) == 720, len(out)
    assert Counter(verdict(r["prompt"]) for r in out) == {"MATCH": 480, "OMISSION": 120, "FABRICATION": 120}
    rng = random.Random(617)
    rng.shuffle(out)
    dest = LANE / "data" / "sra-train-sft-rework-v1.jsonl"
    with open(dest, "w") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(json.dumps({"rows": len(out), "verdicts": dict(Counter(verdict(r["prompt"]) for r in out)), "sha256": sha, "dest": str(dest)}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
