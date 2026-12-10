#!/usr/bin/env python3
"""Content verification + second-seat recount for alt6 Harden.

Content verification: print raw predictions firsthand (base + tuned).
Second-seat recount: independent re-implementation of exact-match from
the raw prediction files + eval.jsonl (no import of score.py).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ITEMS = {"authz", "indexes", "rate_limit", "monitoring"}
gold = [json.loads(l) for l in open(HERE / "eval.jsonl")]


def parse(raw):
    t = str(raw).strip()
    if not t:
        return None
    low = t.lower()
    if low in ("none",):
        return set()
    first = low.splitlines()[0]
    parts = [p.strip().strip("\"'.,;:") for p in first.split(",")]
    parts = [p for p in parts if p]
    if parts and all(p in ITEMS for p in parts):
        return set(parts)
    return None


for tag in ("base", "617", "618", "619"):
    preds = [json.loads(l) for l in open(HERE / f"predictions-{tag}.jsonl")]
    print(f"--- {tag}: first 6 raw predictions ---")
    for i, p in enumerate(preds[:6]):
        print(f"  {p['id']} gold={gold[i]['label']} pred={p['prediction']!r}")
    print(f"  distinct prediction strings: {len(set(p['prediction'] for p in preds))}")

print("--- base: 3 invalid examples ---")
preds = [json.loads(l) for l in open(HERE / "predictions-base.jsonl")]
shown = 0
for i, p in enumerate(preds):
    if shown >= 3:
        break
    if parse(p["prediction"]) is None:
        print(f"  {p['id']} gold={gold[i]['label']} pred={p['prediction']!r}")
        shown += 1

print("--- tuned 617: sample across the file (rows 1,9,17,25,41,57,73,80) ---")
preds = [json.loads(l) for l in open(HERE / "predictions-617.jsonl")]
for i in (0, 8, 16, 24, 40, 56, 72, 79):
    print(f"  {preds[i]['id']} gold={gold[i]['label']} pred={preds[i]['prediction']!r}")

print("--- SECOND-SEAT RECOUNT (independent re-implementation) ---")
for tag in ("base", "617", "618", "619"):
    preds = [json.loads(l) for l in open(HERE / f"predictions-{tag}.jsonl")]
    exact = 0
    invalid = 0
    for i, g in enumerate(gold):
        p = parse(preds[i]["prediction"])
        if p is None:
            invalid += 1
            p = set()
        if p == set(g["label"]):
            exact += 1
    print(f"  {tag}: exact {exact}/80 = {exact/80:.4f}  invalid {invalid}")
print("RECOUNT-DONE")
