#!/usr/bin/env python3
"""recon20: convert frozen train_sft rows to the proven #09/#17 conversational
shape {"prompt": [{"role":"user",...}, {"role":"assistant",...}]}.

Source of truth: train.jsonl (frozen, sha ea8bcde8...) + build_dataset.py's
build_prompt/gold_output (classify) and build_callsite_prompt/
gold_callsite_output (call-site). The frozen train_sft.jsonl is NEVER
modified; this writes train-conv.jsonl + train-conv-audit.json.

Verification baked in: for every converted row, user + "\\n" + assistant
must reproduce the frozen train_sft.jsonl "text" field exactly (same
multiset, and same order is reported). Any mismatch aborts.
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_dataset import (  # noqa: E402
    build_callsite_prompt,
    build_prompt,
    gold_callsite_output,
    gold_output,
)

train = [json.loads(l) for l in open(HERE / "train.jsonl")]
sft = [json.loads(l) for l in open(HERE / "train_sft.jsonl")]
assert len(train) == 1500, len(train)
assert len(sft) == 1689, len(sft)

out_rows = []
audit = []
for r in train:
    out_rows.append({"prompt": [
        {"role": "user", "content": build_prompt(r)},
        {"role": "assistant", "content": gold_output(r)}]})
    audit.append({"line": len(out_rows) - 1, "id": r["id"],
                  "label": r["label"], "mode": "classify",
                  "change_type": r["change_type"]})
n_classify = len(out_rows)
for r in train:
    if r.get("call_site"):
        out_rows.append({"prompt": [
            {"role": "user", "content": build_callsite_prompt(r)},
            {"role": "assistant", "content": gold_callsite_output(r)}]})
        audit.append({"line": len(out_rows) - 1, "id": r["id"],
                      "label": r["label"], "mode": "callsite",
                      "change_type": r["change_type"]})
n_callsite = len(out_rows) - n_classify
assert len(out_rows) == 1689, len(out_rows)
assert n_callsite == 189, n_callsite

# --- verification 1: reconstruction reproduces frozen train_sft text ---
recon = []
for row in out_rows:
    msgs = row["prompt"]
    assert len(msgs) == 2 and msgs[0]["role"] == "user" \
        and msgs[1]["role"] == "assistant"
    assert "[INST]" not in msgs[0]["content"]
    assert "[/INST]" not in msgs[0]["content"]
    recon.append(msgs[0]["content"] + "\n" + msgs[1]["content"])
frozen_texts = [r["text"] for r in sft]
assert Counter(recon) == Counter(frozen_texts), "multiset mismatch vs frozen train_sft"
order_match = recon == frozen_texts
print(f"rows: {len(out_rows)} (classify {n_classify} + callsite {n_callsite})")
print(f"reconstruction multiset == frozen train_sft text: True")
print(f"reconstruction order == frozen train_sft order: {order_match}")

# --- verification 2: label counts preserved ---
labels = Counter(a["label"] for a in audit if a["mode"] == "classify")
print(f"classify label counts: {dict(labels)}")
assert labels == {"BREAKING": 500, "NON-BREAKING": 500, "NEW-FEATURE": 500}
cs_labels = Counter(a["label"] for a in audit if a["mode"] == "callsite")
print(f"callsite label counts: {dict(cs_labels)}")

# --- verification 3: assistant content == gold for every row ---
for row, a in zip(out_rows, audit):
    src = next(r for r in train if r["id"] == a["id"])
    expect = (gold_output(src) if a["mode"] == "classify"
              else gold_callsite_output(src))
    assert row["prompt"][1]["content"] == expect
print("assistant content == gold_output for all 1689 rows: True")

with open(HERE / "train-conv.jsonl", "w") as f:
    for row in out_rows:
        f.write(json.dumps(row) + "\n")
with open(HERE / "train-conv-audit.json", "w") as f:
    json.dump(audit, f, indent=2)
print("wrote train-conv.jsonl + train-conv-audit.json")
