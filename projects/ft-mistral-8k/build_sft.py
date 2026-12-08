#!/usr/bin/env python3
"""Build SFT text rows from data/train.jsonl.

Renders each row through the Ministral chat template with a PINNED system
message (the hub template otherwise injects a date-stating default system
prompt, which would drift train-vs-eval renders across days — same pin as
eval.py; ft-mistral lane practice). Text = full rendered conversation
(system + user prompt + assistant completion) + EOS.
"""
import json, sys
from transformers import AutoTokenizer

PINNED_SYSTEM = "Classify the filing event. Answer with exactly one label."

def main():
    base = sys.argv[1] if len(sys.argv) > 1 else "models/Ministral-3-8B-Instruct-2512-BF16"
    tok = AutoTokenizer.from_pretrained(base)
    rows = [json.loads(l) for l in open("data/train.jsonl") if l.strip()]
    out = []
    for r in rows:
        msgs = [
            {"role": "system", "content": PINNED_SYSTEM},
            {"role": "user", "content": r["prompt"]},
            {"role": "assistant", "content": r["completion"]},
        ]
        text = tok.apply_chat_template(msgs, tokenize=False)
        assert PINNED_SYSTEM in text, "system pin missing from render"
        assert r["completion"] in text, "completion missing from render"
        if not text.endswith("</s>"):
            text += "</s>"
        out.append({"text": text})
    with open("runs/sft_train.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    import statistics
    lens = [len(tok(o["text"])["input_ids"]) for o in out]
    print(f"sft rows: {len(out)}  token len mean={statistics.mean(lens):.0f} "
          f"max={max(lens)} p95={sorted(lens)[int(0.95*len(lens))]}")

if __name__ == "__main__":
    main()
