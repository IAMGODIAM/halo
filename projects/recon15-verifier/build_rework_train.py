# #15 REWORK — build the upweighted SFT training file.
# Intervention: break the "answer field present -> TRUST" shortcut on the two
# ABSTAIN fault types where the answer field is still present in the output
# (stale_data: retrieved_at 3 days old; partial_data: answer-critical field
# missing). Round 1 (76 steps, 600 rows) left stale fab 0.9444 and partial
# fab 0.6667 — those two regressions (+0.6111 / +0.6667) outweighed the fixes.
# Change: each stale_data and partial_data train row appears 3x (original +
# 2 extra copies). All other rows appear once. No new data, no eval rows,
# no generator change. Deterministic shuffle, seed 617.
import json, random
from generate_dataset import build_prompt
rows = [json.loads(l) for l in open("data/train.jsonl")]
assert len(rows) == 600, len(rows)
assert all(r["id"].startswith("tr-") for r in rows), "train only"
out = []
counts = {}
for r in rows:
    n = 3 if r["fault"] in ("stale_data", "partial_data") else 1
    for _ in range(n):
        out.append({"text": build_prompt(r) + " " + r["output"]})
    counts[r["fault"]] = counts.get(r["fault"], 0) + n
random.Random(617).shuffle(out)
with open("runs/sft_train_rework.jsonl", "w") as f:
    for rec in out:
        f.write(json.dumps(rec) + "\n")
print("rework sft rows:", len(out))
print("per-fault row counts:", dict(sorted(counts.items())))
# verdict balance of the rework file (from the source rows)
from collections import Counter
src = []
for r in rows:
    n = 3 if r["fault"] in ("stale_data", "partial_data") else 1
    src += [r["verdict"]] * n
print("verdict balance:", dict(Counter(src)))
