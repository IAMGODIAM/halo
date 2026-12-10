#!/usr/bin/env python3
"""Token-length probe for alt6 Harden (ft-mistral).

Renders train + eval prompts exactly as Halo/eval.py render them
(apply_chat_template on the single user message, add_generation_prompt)
and reports token-length distribution vs max_length 1024.
"""
import json
import sys
from pathlib import Path

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"


def main():
    from transformers import AutoTokenizer
    import statistics
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    # Import the instruction from eval.py so the probe renders identically.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval import INSTRUCTION  # noqa: E402
    for name, field in (("train-conv.jsonl", "prompt"), ("eval.jsonl", "code")):
        path = Path(__file__).resolve().parent / name
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        lens = []
        for r in rows:
            if field == "prompt":
                content = r["prompt"][0]["content"]
            else:
                content = INSTRUCTION + "\n\nCode:\n" + r["code"]
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False, add_generation_prompt=True)
            lens.append(len(tok(rendered)["input_ids"]))
        lens.sort()
        n = len(lens)
        print(f"{name}: n={n} min={lens[0]} p50={lens[n//2]} "
              f"p90={lens[int(n*0.9)]} max={lens[-1]} "
              f"over_1024={sum(1 for x in lens if x > 1024)}")
    print("PROBE-DONE")


if __name__ == "__main__":
    main()
