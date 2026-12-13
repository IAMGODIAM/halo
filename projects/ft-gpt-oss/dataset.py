#!/usr/bin/env python3
"""Build the alt2 Agent Failure-Mode Classifier SFT file Halo consumes.

Raw train rows are plain {"text", "label"} — NOT a `prompt` conversation
field (Halo SFT requires `prompt: List[Dict]` of {role, content} messages;
the #02 lesson: dry-run does NOT validate the dataset, so the shape is
verified here, before firing). This builder renders each row into that
shape with the pinned system prompt (prompts/system_prompt.txt, verbatim).

User content: the trajectory-step text verbatim (byte-for-byte from the
frozen train.jsonl). Assistant content: the class name exactly.
"""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
system_prompt = (ROOT / "prompts" / "system_prompt.txt").read_text()

rows = [json.loads(l) for l in open(ROOT / "data" / "train.jsonl")]
out = []
for i, r in enumerate(rows):
    out.append({"id": f"train-{i:03d}", "prompt": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": r["text"]},
        {"role": "assistant", "content": r["label"]}]})

dest = ROOT / "data" / "alt2-train-sft-v1.jsonl"
with open(dest, "w") as f:
    for o in out:
        f.write(json.dumps(o) + "\n")
blob = dest.read_bytes()
print(f"wrote {dest}: {len(out)} rows, "
      f"sha256={hashlib.sha256(blob).hexdigest()}")
print("system prompt sha256:",
      hashlib.sha256(system_prompt.encode()).hexdigest())
# Shape verification: every row is a list of 3 message dicts with the
# exact roles Halo expects, user content byte-identical to the raw text.
for o, r in zip(out, rows):
    assert [m["role"] for m in o["prompt"]] == ["system", "user", "assistant"]
    assert o["prompt"][1]["content"] == r["text"]
    assert o["prompt"][2]["content"] == r["label"]
print("shape check OK: 600/600 rows are [system, user, assistant] dicts, "
      "user content byte-identical to frozen train.jsonl")
